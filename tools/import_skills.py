"""Import reference clips from a SKILLS manifest, keeping the deployed s2 policy."""

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import onnx

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "assets/dances"
POLICIES = ROOT / "assets/hunter_deploy/src/ec_controller/config/policy"


def checked(path: Path, digest: str) -> Path:
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"校验失败 {path}")
    return path


def install(robot: str, inputs: dict) -> None:
    model = onnx.load(POLICIES / robot / "mimic.onnx")
    meta = {p.key: p.value for p in model.metadata_props}
    entries = {
        item["key"]: item for item in json.loads((LIBRARY / "library.json").read_text())
    }
    # Keep original paths for checksum verification of older training runs.
    keys = {
        name: re.sub(r"^[A-Za-z]\d+_", "", Path(name).stem)
        for name in inputs["motions"]
    }
    if len(inputs["motions"]) != len(entries) or set(keys.values()) != entries.keys():
        raise ValueError("训练动作与动作库清单不一致")
    with tempfile.TemporaryDirectory(dir=ROOT / "assets") as tmp:
        stage = Path(tmp)
        for name in inputs["motions"]:
            source = checked(Path(name), inputs["hashes"][name])
            item = entries[keys[name]]
            expected = round((item["source_frames"] - 1) * 50 / item["source_fps"]) + 1
            with np.load(source, allow_pickle=False) as data:
                if (
                    data["fps"].item() != 50
                    or len(data["joint_pos"]) != expected
                    or data["joint_names"].tolist() != meta["joint_names"].split(",")
                ):
                    raise ValueError(source)
                np.savez_compressed(
                    stage / f"{item['key']}.npz",
                    joint_names=data["joint_names"],
                    position=data["joint_pos"],
                    rotation=data["root_quat_w"],
                    translation=data["root_pos_w"],
                )
        for path in stage.glob("*.npz"):
            path.replace(LIBRARY / robot / path.name)
    print(robot, len(entries), "clips imported")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--robot")
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text())
    for robot in [args.robot] if args.robot else manifest:
        install(robot, manifest[robot])


if __name__ == "__main__":
    main()
