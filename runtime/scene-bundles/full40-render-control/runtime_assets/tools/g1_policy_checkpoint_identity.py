"""Small, reproducible identity for a local Hugging Face checkpoint.

Weight transfer checksums are verified separately. These metadata hashes and
weight sizes identify which local checkpoint a running server actually loaded.
"""
import hashlib
import json
from pathlib import Path


def checkpoint_identity(checkpoint):
    root = Path(checkpoint).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Checkpoint is not a directory: {root}")
    config = root / "config.json"
    index = root / "model.safetensors.index.json"
    state = root / "trainer_state.json"
    metadata = {"config.json": hashlib.sha256(config.read_bytes()).hexdigest()}
    if index.is_file():
        raw = index.read_bytes()
        metadata[index.name] = hashlib.sha256(raw).hexdigest()
        names = sorted(set(json.loads(raw)["weight_map"].values()))
    else:
        names = ["model.safetensors"]
    if not names:
        raise ValueError(f"No checkpoint weight shards declared by {index}")
    weights = []
    for name in names:
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Invalid checkpoint weight path: {name}")
        weights.append({"path": name, "bytes": path.stat().st_size})
    step = None
    if state.is_file():
        raw = state.read_bytes()
        metadata[state.name] = hashlib.sha256(raw).hexdigest()
        step = int(json.loads(raw)["global_step"])
    return {"checkpoint": str(root), "global_step": step,
            "metadata_sha256": metadata, "weight_files": weights}


def verify_model_identity(info, parameters):
    from g1_policy_api import API_VERSION, ACTION_SPACE

    if not isinstance(info, dict):
        raise ValueError("get_model_info did not return an identity object")
    if info.get("identity_version") != "g1-gr00t-model-info-v1":
        raise ValueError("Unsupported GR00T model identity version")
    expected = checkpoint_identity(parameters["checkpoint"])
    for field, value in expected.items():
        if info.get(field) != value:
            raise ValueError(f"GR00T model identity mismatch for {field}: "
                             f"expected {value!r}, server returned {info.get(field)!r}")
    expected_step = parameters.get("expected_global_step")
    if expected_step is not None and info.get("global_step") != int(expected_step):
        raise ValueError(f"Expected checkpoint step {expected_step}, got {info.get('global_step')}")
    for field, value in (("policy_api_version", API_VERSION), ("action_space", ACTION_SPACE),
                         ("frequency_hz", 50.0), ("embodiment_tag", "UNITREE_G1_SONIC")):
        if info.get(field) != value:
            raise ValueError(f"GR00T execution profile mismatch for {field}: {info.get(field)!r}")
    rtc_expected = parameters.get("rtc", {"enabled": False})
    rtc_actual = info.get("rtc", {"enabled": False})
    if bool(rtc_actual.get("enabled")) != bool(rtc_expected.get("enabled")):
        raise ValueError("GR00T RTC enabled state differs from the selected policy configuration")
    if rtc_expected.get("enabled"):
        if info.get("capabilities", {}).get("rtc") is not True:
            raise ValueError("The selected GR00T server does not advertise RTC capability")
        for field in ("method", "ramp_rate"):
            if rtc_actual.get(field) != rtc_expected.get(field):
                raise ValueError(f"GR00T RTC profile mismatch for {field}: "
                                 f"expected {rtc_expected.get(field)!r}, got {rtc_actual.get(field)!r}")
    return info
