"""Commands for the four active scenes."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from .env import ROOT, SCENES, SceneEnv


def main():
    p = argparse.ArgumentParser(description="Four-scene MuJoCo workspace")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List the four scenes")
    view = sub.add_parser("view", help="Interactive MuJoCo viewer; starts paused")
    view.add_argument("scene", choices=SCENES, nargs="?", default="reference_apartment")
    view.add_argument("--robot", action="store_true")
    view.add_argument("--controller",choices=["none","wbc"],default="none")
    view.add_argument("--layout", action="store_true", help="Start source-backed layout editing (MuJoCo or dual)")
    view.add_argument("--task", help="Task ID, e.g. H09, O08, O09, R08, I01-I10; MuJoCo / dual")
    view.add_argument("--backend", choices=["dual","native","isaac","mujoco"], default="dual")
    sub.add_parser("launch", help="Graphical scene selector")
    render = sub.add_parser("render", help="Render PNG images and a local HTML gallery")
    render.add_argument("scene", choices=["all", *SCENES], nargs="?", default="all")
    render.add_argument("--robot", action="store_true")
    render.add_argument("--backend", choices=["dual","native","isaac","mujoco"], default="dual")
    render.add_argument("--view", choices=["both", "top", "overview"], default="both")
    render.add_argument("--width", type=int, default=1200)
    render.add_argument("--height", type=int, default=1000)
    render.add_argument("--output", type=Path, default=None)
    check = sub.add_parser("validate", help="Compile all eight models and check interactions/physics")
    check.add_argument("--steps", type=int, default=100)
    args = p.parse_args()
    if args.command == "list":
        for key, label in SCENES.items():
            print(f"{key:24} {label}")
    elif args.command == "view":
        if args.layout and args.backend!='mujoco':p.error('Layout editing is in MuJoCo: use --backend mujoco; Isaac mirrors previews automatically')
        if args.controller!='none' and args.backend!='dual':p.error('--controller wbc currently requires --backend dual')
        if args.task and args.backend not in ('mujoco','dual'):p.error('--task requires --backend dual or mujoco')
        if args.backend in ('native','isaac') and args.robot: p.error('G1 使用 --backend mujoco --robot；Isaac 为同源场景原生 PhysX')
        executable = str(ROOT / '.isaac-venv/bin/python') if args.backend in ('dual','isaac','native') else sys.executable
        script = {'dual':'dual_engine_view.py','native':'isaac_native_view.py','isaac':'isaac_native_view.py','mujoco':'view_scene.py'}[args.backend]
        return subprocess.call([executable, str(ROOT / script), args.scene] + (["--robot"] if args.robot else []) + (["--task",args.task] if args.task else []) + (["--layout"] if args.layout else []) + (["--controller",args.controller] if args.controller!='none' else []))
    elif args.command == "launch":
        return subprocess.call([sys.executable, str(ROOT / "launch.py")])
    elif args.command == "render":
        if args.backend == 'dual':
            if args.output or args.view != 'both' or args.width != 1200 or args.height != 1000:
                p.error('dual 当前输出 1200×900 总览到 artifacts/dual_engine；使用 dual_engine_view.py 调整运行选项')
            for key in SCENES if args.scene == 'all' else [args.scene]:
                result = subprocess.call([str(ROOT / '.isaac-venv/bin/python'),str(ROOT / 'dual_engine_view.py'),key,'--render'] + (['--robot'] if args.robot else []))
                if result: return result
            return 0
        if args.backend in ('native','isaac'):
            if args.robot: p.error('Isaac 场景入口不含 G1；使用 --backend mujoco --robot')
            if args.output or args.view != 'both' or args.width != 1200 or args.height != 1000:
                p.error('native 当前固定输出 1440×1080 总览及俯视到 artifacts/isaac_native')
            for key in SCENES if args.scene == 'all' else [args.scene]:
                result = subprocess.call([str(ROOT / '.isaac-venv/bin/python'),str(ROOT / 'isaac_native_view.py'),key,'--render'])
                if result: return result
            return 0
        args.output = args.output or ROOT / 'artifacts' / ('isaacsim' if args.backend == 'isaac' else 'mujoco')
        from PIL import Image
        args.output.mkdir(parents=True, exist_ok=True)
        rows = []
        for key in SCENES if args.scene == "all" else [args.scene]:
            with SceneEnv(key, robot=args.robot) as env:
                cells = []
                for view_name in ("top", "overview") if args.view == "both" else [args.view]:
                    name = f"{key}{'_g1' if args.robot else ''}_{view_name}.png"
                    Image.fromarray(env.render(view_name, width=args.width, height=args.height)).save(args.output/name)
                    cells.append(f'<figure><img src="{name}"><figcaption>{view_name}</figcaption></figure>')
                    print(args.output/name, flush=True)
                rows.append(f'<section><h2>{SCENES[key]} · {key}</h2><div>{"".join(cells)}</div></section>')
        (args.output / "index.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Humanoidbench MuJoCo</title><style>body{font:16px sans-serif;background:#eef1f5;margin:24px}section{background:white;padding:16px;margin:16px 0}div{display:flex}figure{margin:8px;flex:1;min-width:0}img{width:100%}</style><h1>四场景 · MuJoCo 实际渲染</h1>' + ''.join(rows) + '</html>', encoding="utf8")
    elif args.command == "validate":
        from .validation import validate
        return validate(args.steps)
    return 0
