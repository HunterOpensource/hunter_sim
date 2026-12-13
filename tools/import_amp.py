"""Install AMP walking policies from a training archive, preserving SuperMimic."""

import argparse
import hashlib
import json
import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import onnx
import yaml

DEPLOY = Path(__file__).resolve().parents[1] / "assets/hunter_deploy/src"
TASKS = {
    "hunter130s": "Hunter130S-AMP-Flat",
    "hunter130_25dof": "Hunter130-25DoF-AMP-Flat",
    "hunter130_29dof": "Hunter130-29DoF-AMP-Flat",
}


def prepare(source: Path, robot: str, manifest: dict, output: Path) -> None:
    entry = manifest["models"][robot]
    step = manifest["target_iteration"]
    if entry["task"] != TASKS[robot] or entry["policy_validation"]["pt_step"] != step:
        raise ValueError(f"{robot} 任务或检查点与清单不一致")

    def read(name: str) -> bytes:
        data = (source / robot / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["files"][name]["sha256"]:
            raise ValueError(f"{robot}/{name} 校验失败")
        return data

    # BaseLoader reads tagged training configs as data without loading Python objects.
    env = yaml.load(read("params/env.yaml"), Loader=yaml.BaseLoader)
    actor = env["observations"]["actor"]
    dt = float(env["sim"]["mujoco"]["timestep"]) * int(env["decimation"])
    if (
        not math.isclose(dt, 0.02)
        or int(actor["history_length"]) != 4
        or actor["history_ordering"] != "time"
    ):
        raise ValueError(f"{robot} 控制周期或观测历史与仿真不匹配")

    model = onnx.load_model_from_string(read("policy.onnx"))
    meta = {prop.key: prop.value for prop in model.metadata_props}
    xml = DEPLOY / "ec_description/robots" / robot / "xmls" / f"{robot}.xml"
    joints = ET.parse(xml).findall("./worldbody//joint")
    if [joint.attrib["name"] for joint in joints] != meta["joint_names"].split(","):
        raise ValueError(f"{robot} 策略关节顺序与模型不匹配")

    meta["robot"] = robot
    meta["run_path"] = f"{entry['task']}/model_{step}.pt"
    meta["source_sha256"] = entry["files"]["policy.onnx"]["sha256"]
    meta["stand_height"] = env["scene"]["entities"]["robot"]["init_state"]["pos"][2]
    meta.pop("clip_actions", None)
    if entry["simulation_action_clip"] is not None:
        meta["clip_actions"] = str(entry["simulation_action_clip"])
    onnx.helper.set_model_props(model, meta)
    onnx.checker.check_model(model)
    onnx.save(model, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    source = parser.parse_args().source
    manifest = json.loads((source / "manifest.json").read_text())
    dest = DEPLOY / "ec_controller/config/policy"
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        for robot in TASKS:
            prepare(source, robot, manifest, Path(temp) / f"{robot}.onnx")
        for robot in TASKS:
            target = dest / robot / "amp.onnx"
            target.parent.mkdir(parents=True, exist_ok=True)
            (Path(temp) / f"{robot}.onnx").replace(target)
            print(f"{robot}  {target}")


if __name__ == "__main__":
    main()
