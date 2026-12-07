"""Isaac Sim 5.1 headless lighting check. Run via the installation's python.sh or python.bat."""
import argparse
import json
import math
from pathlib import Path
import time


def parse_region(value):
    name, separator, raw = value.partition("=")
    if not name or not separator:
        raise argparse.ArgumentTypeError("Use NAME=x0,y0,x1,y1 in normalized image coordinates")
    try:
        x0, y0, x1, y1 = (float(v) for v in raw.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Four coordinates are required") from exc
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise argparse.ArgumentTypeError("Expected a nonempty rectangle within [0, 1]")
    return name, (x0, y0, x1, y1)


def summarize_pixels(image):
    import numpy as np
    rgb = image[..., :3].astype(np.float64)
    luma = rgb @ [0.2126, 0.7152, 0.0722]
    return {"pixel_count": int(luma.size), "luma_8bit_p05_p50_p95": np.percentile(luma, [5, 50, 95]).tolist(),
            "near_white_all_rgb_ge_250": float((rgb.min(axis=-1) >= 250).mean()),
            "near_black_all_rgb_le_12": float((rgb.max(axis=-1) <= 12).mean())}


def apply_settings(settings, values):
    for key, value in values.items():
        if isinstance(value, bool):
            settings.set_bool(key, value)
        elif isinstance(value, int):
            settings.set_int(key, value)
        elif isinstance(value, float):
            settings.set_float(key, value)
        elif isinstance(value, str):
            settings.set_string(key, value)
        elif isinstance(value, list):
            settings.set(key, value)


def check(app, args, profile):
    import carb.settings
    import numpy as np
    import omni.kit.app
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Usd, UsdGeom, UsdLux

    context = omni.usd.get_context()
    if context.open_stage(str(args.stage.resolve())) is False:
        raise RuntimeError(f"Could not open {args.stage}")
    for _ in range(4):
        app.update()
    deadline = time.monotonic() + 180
    while context.get_stage_loading_status()[2]:
        if time.monotonic() > deadline:
            raise RuntimeError("Scene dependencies are still loading after 180 seconds")
        app.update()

    stage = context.get_stage()
    camera = args.camera or profile["camera_by_entry"].get(args.stage.name)
    camera_prim = stage.GetPrimAtPath(camera) if camera else None
    if not camera_prim or not camera_prim.IsA(UsdGeom.Camera):
        raise ValueError(f"Camera not in stage: {camera}. Pass --camera /path/to/camera")
    width, height = profile["resolution"]
    settings = carb.settings.get_settings()
    reference = json.loads(args.match.read_text(encoding="utf-8")) if args.match else None
    if reference:
        if (reference["camera"] != camera or reference["resolution"] != [width, height]
                or reference["requested"] != profile["settings"] or reference["roi"] != dict(
                    (name, list(rect)) for name, rect in args.roi)):
            raise ValueError("A/B requires the same camera, resolution, requested settings and ROI definitions")
        apply_settings(settings, {k: v for k, v in reference["recorded"].items()
                                  if k.startswith("/rtx/post/tonemap/") and v is not None})

    product = rep.create.render_product(camera, (width, height))
    annotator = rep.AnnotatorRegistry.get_annotator("rgb")
    annotator.attach([product])
    apply_settings(settings, profile["settings"])
    samples = profile["settings"]["/rtx/pathtracing/totalSpp"]
    per_frame = profile["settings"]["/rtx/pathtracing/spp"]
    rep.orchestrator.set_capture_on_play(False)
    app.update()
    rep.orchestrator.step(delta_time=0.0, rt_subframes=math.ceil(samples / per_frame), pause_timeline=True)
    rep.orchestrator.wait_until_complete()
    rgb = np.asarray(annotator.get_data()).copy()
    if rgb.ndim != 3 or rgb.shape[:2] != (height, width) or rgb.shape[-1] < 3 or rgb.dtype != np.uint8:
        raise RuntimeError(f"Unexpected RGB data ({rgb.shape}, {rgb.dtype}); capture did not complete")
    measured = {}
    for name, (x0,y0,x1,y1) in args.roi:
        pixels = rgb[int(y0*height):math.ceil(y1*height), int(x0*width):math.ceil(x1*width)]
        measured[name] = summarize_pixels(pixels)
    lights = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI)
              and UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.invisible]
    def plain(value):
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        return list(value)
    def read_settings(keys):
        return {k: plain(settings.get(k)) for k in keys}
    def overrides(prim):
        if not prim:
            return {}
        return {a.GetName():str(a.Get()) for a in prim.GetAttributes()
                if a.HasAuthoredValueOpinion() and a.GetName().startswith(("omni:rtx:", "rtx:"))}
    frame = UsdGeom.Camera(stage.GetPrimAtPath(camera)).GetCamera(Usd.TimeCode.Default())
    signature = {"position_basis": [v for row in frame.transform for v in row],
                 "horizontal_aperture":frame.horizontalAperture, "vertical_aperture":frame.verticalAperture,
                 "focal_length":frame.focalLength}
    if reference and signature != reference["camera_signature"]:
        raise ValueError("The two composed camera transforms or lenses differ")
    report = {"stage":str(args.stage.resolve()), "camera":camera,"camera_signature":signature,
              "resolution":[width,height],"kit_version":omni.kit.app.get_app().get_build_version(),
              "requested":profile["settings"],"effective_global":read_settings(profile["settings"]),
              "recorded":read_settings(profile["record_only"]),"camera_overrides":overrides(stage.GetPrimAtPath(camera)),
              "render_product_overrides":overrides(stage.GetPrimAtPath(str(product.path))),
              "active_light_count":len(lights),"whole_frame":summarize_pixels(rgb),
              "roi":dict(args.roi),"region_results":measured}
    if reference:
        report["reference_report"] = str(args.match.resolve())
        report["changed_readback_keys"] = [k for k in profile["record_only"] if reference["recorded"].get(k) != report["recorded"][k]]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False),encoding="utf-8")
    print(f"Lighting report: {args.output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",type=Path)
    parser.add_argument("--camera", help="Named USD camera used for the original capture")
    parser.add_argument("--output", required=True, type=Path,help="Output JSON")
    parser.add_argument("--match", type=Path,help="Reference JSON from the same camera and ROI")
    parser.add_argument("--resolution", metavar="WIDTHxHEIGHT", help="Use the original capture size")
    parser.add_argument("--roi",action="append",type=parse_region,default=[],metavar="NAME=x0,y0,x1,y1")
    args = parser.parse_args()
    if not args.stage.is_file():
        parser.error(f"Stage file not found: {args.stage}")
    if len({name for name,_ in args.roi}) != len(args.roi):
        parser.error("ROI names must be distinct")
    profile = json.loads(Path(__file__).with_name("isaac51_profile.json").read_text(encoding="utf-8"))
    if args.resolution:
        try:
            width, height = (int(v) for v in args.resolution.lower().split("x"))
            if width < 1 or height < 1:
                raise ValueError
        except ValueError:
            parser.error("Use a positive resolution such as 1920x1080")
        profile["resolution"] = [width, height]
    from isaacsim import SimulationApp
    app = SimulationApp({"headless":True, "renderer":"PathTracing", "width":profile["resolution"][0],
                         "height":profile["resolution"][1],
                         "samples_per_pixel_per_frame":profile["settings"]["/rtx/pathtracing/spp"]})
    try:
        check(app,args,profile)
    finally:
        app.close()


if __name__ == "__main__":
    main()

