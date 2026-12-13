"""Install locally verified SKILLS tracking exports alongside the live mocap policy."""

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


def install(run: Path, robot: str, inputs: dict, *, policies_only: bool = False) -> None:
    folder = run / robot
    report = json.loads((folder / "verification.json").read_text())
    if not (
        report["verified"]
        and report["robot"] == robot
        and report["checkpoint"] == "final"
        and report["added_steps"] == inputs["iterations"]
    ):
        raise ValueError(f"{robot} 尚未验证最终权重")
    files = report["files"]
    for name, info in files.items():
        checked(folder / "final" / name, info["sha256"])
    model = onnx.load(folder / "final/policy_motion.onnx")
    meta = {p.key: p.value for p in model.metadata_props}
    dest = POLICIES / robot
    original = {p.key: p.value for p in onnx.load(dest / "mimic.onnx").metadata_props}
    for key in (
        "joint_names",
        "action_scale",
        "joint_stiffness",
        "joint_damping",
        "default_joint_pos",
        "goal_frame_offsets",
        "observation_names",
        "reference_source",
        "requires_odometry",
    ):
        if meta[key] != original[key]:
            raise ValueError(f"{robot} 的 {key} 与原部署不匹配")
    for key in (
        "robot",
        "stand_height",
        "policy_dt",
        "reference_frames",
        "reference_stride",
    ):
        meta[key] = original[key]
    meta.update(
        checkpoint_step=str(report["cumulative_steps"]),
        skills_steps=str(report["added_steps"]),
        source_sha256=files["policy_motion.onnx"]["sha256"],
        actor_sha256=files["actor.pt"]["sha256"],
    )
    onnx.helper.set_model_props(model, meta)
    onnx.checker.check_model(model)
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
        onnx.save(model, stage / "skills.onnx")
        motions = [] if policies_only else inputs["motions"]
        for name in motions:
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
        (stage / "skills.onnx").replace(dest / "skills.onnx")
    print(robot, meta["checkpoint_step"], len(motions), "clips imported")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--robot")
    parser.add_argument(
        "--policies-only", action="store_true", help="只导入策略，保留现有参考动作"
    )
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text())
    for robot in [args.robot] if args.robot else manifest:
        install(args.run, robot, manifest[robot], policies_only=args.policies_only)


if __name__ == "__main__":
    main()
