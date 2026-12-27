"""Import Hunter ONNX exports and configs from the local AMP / SuperMimic archive."""

import argparse
import hashlib
import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import onnx
import yaml

from import_amp import DEPLOY, TASKS


def prepare(source: Path, robot: str, hashes: dict, output: Path) -> None:
    def checked(path: Path) -> str:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes[path.relative_to(source).as_posix()] != digest:
            raise ValueError(f"校验失败 {path}")
        return digest

    xml = DEPLOY / "ec_description/robots" / robot / "xmls" / f"{robot}.xml"
    names = [j.attrib["name"] for j in ET.parse(xml).findall("./worldbody//joint")]
    amp = source / "amp" / robot
    env = yaml.load((amp / "config/env.yaml").read_text(), Loader=yaml.BaseLoader)
    agent = yaml.load((amp / "config/agent.yaml").read_text(), Loader=yaml.BaseLoader)
    height = env["scene"]["entities"]["robot"]["init_state"]["pos"][2]
    dt = float(env["sim"]["mujoco"]["timestep"]) * int(env["decimation"])
    actor = env["observations"]["actor"]
    if (
        dt != 0.02
        or actor["history_length"] != "4"
        or actor["history_ordering"] != "time"
    ):
        raise ValueError(f"{robot} AMP 控制周期或历史帧不匹配")
    (checkpoint,) = amp.glob("model_*.pt")
    checked(checkpoint)

    mimic = source / "supermimic" / robot
    config = json.loads((mimic / "config/config.json").read_text())
    status = json.loads((mimic / "config/status.json").read_text())
    if status["checkpoint"] != "final" or status["state"] != "completed":
        raise ValueError(f"{robot} SuperMimic 缺少完成记录")

    for kind, path in (
        ("amp", amp / "policy.onnx"),
        ("mimic", mimic / "policy_motion.onnx"),
    ):
        digest = checked(path)
        model = onnx.load(path)
        meta = {p.key: p.value for p in model.metadata_props}
        deploy = json.loads((path.parent / "config/deploy.json").read_text())
        if (
            deploy["sha256"] != digest
            or deploy["control_hz"] != 50
            or meta["joint_names"].split(",") != names
        ):
            raise ValueError(f"{path} 型号、控制频率或关节顺序错误")
        meta.update(
            robot=robot, source_sha256=digest, stand_height=height, policy_dt=str(dt)
        )
        if kind == "amp":
            meta["run_path"] = f"{TASKS[robot]}/{checkpoint.name}"
            meta.pop("clip_actions", None)
            if agent["clip_actions"] != "null":
                meta["clip_actions"] = str(agent["clip_actions"])
            width = 4 * (9 + 3 * len(names))
        else:
            offsets = [float(x) for x in meta["goal_frame_offsets"].split(",")]
            if (
                offsets != list(range(0, 20, 2))
                or meta["reference_source"] != "external"
                or meta["requires_odometry"] != "false"
                or config["motion_fps"] != 50
                or meta["run_path"] != config["runner_cfg"]["run_name"]
                or meta["observation_names"]
                != "projected_gravity,base_ang_vel,joint_pos,joint_vel,actions,command,motion_anchor_ori_b"
            ):
                raise ValueError(f"{robot} SuperMimic 参考窗口或观测不匹配")
            meta.update(
                reference_frames="10",
                reference_stride="2",
                actor_sha256=checked(mimic / "actor.pt"),
                checkpoint_step=str(status["step"]),
            )
            width = 6 + 3 * len(names) + 10 * (2 * len(names) + 6)
        (inp,) = model.graph.input
        (out,) = model.graph.output
        for tensor, name, dim in ((inp, "obs", width), (out, "actions", len(names))):
            shape = tensor.type.tensor_type.shape.dim
            if tensor.name != name or len(shape) != 2 or shape[1].dim_value != dim:
                raise ValueError(f"{path} 输入输出不匹配")
        onnx.helper.set_model_props(model, meta)
        onnx.checker.check_model(model)
        onnx.save(model, output / f"{kind}.onnx")
        print(robot, kind, meta["run_path"], meta.get("checkpoint_step", ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    source = parser.parse_args().source
    hashes = {
        p: h
        for h, p in (
            s.split() for s in (source / "SHA256SUMS").read_text().splitlines()
        )
    }
    dest = DEPLOY / "ec_controller/config/policy"
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        for robot in TASKS:
            output = Path(tmp) / robot
            output.mkdir()
            prepare(source, robot, hashes, output)
        for p in Path(tmp).glob("*/*.onnx"):
            p.replace(dest / p.parent.name / p.name)


if __name__ == "__main__":
    main()
