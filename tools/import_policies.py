"""Import the three Hunter AMP / SuperMimic training bundles for offline inference."""

import argparse
import hashlib
import json
import shutil
import tempfile
import xml.etree.ElementTree as ET
from itertools import pairwise
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
ROBOTS = {"hunter130s": 0.676, "hunter130_25dof": 0.651, "hunter130_29dof": 0.651}


def mlp(state, prefix, widths):
    layers = []
    for i, (before, after) in enumerate(pairwise(widths)):
        layers.append(nn.Linear(before, after))
        if i < len(widths) - 2:
            layers.extend([nn.LayerNorm(after), nn.GELU()])
    network = nn.Sequential(*layers)
    network.load_state_dict(
        {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
    )
    return network


class MotionActor(nn.Module):
    """The motion slice of SuperMimic's MultiEncoderAE with one proprio frame."""

    def __init__(self, state, joints):
        super().__init__()
        self.proprio = 6 + 3 * joints
        self.goal = 10 * (2 * joints + 6)
        hidden = [2048, 1024, 512, 256]
        self.encoder = mlp(state, "encoders.motion.", [self.goal, *hidden, 32])
        self.decoder = mlp(state, "decoder.", [32 + self.proprio, *hidden, joints])
        for name, prefix in (
            ("obs", "obs_normalizer"),
            ("goal", "goal_normalizers.motion"),
        ):
            self.register_buffer(name + "_mean", state[prefix + "._mean"])
            self.register_buffer(name + "_std", state[prefix + "._std"])

    def forward(self, obs):
        proprio, goal = obs.split([self.proprio, self.goal], dim=-1)
        # rsl_rl EmpiricalNormalization used in training has epsilon 0.01.
        proprio = (proprio - self.obs_mean) / (self.obs_std + 0.01)
        goal = (goal - self.goal_mean) / (self.goal_std + 0.01)
        latent = torch.tanh(self.encoder(goal))
        return self.decoder(torch.cat([latent, proprio], dim=-1))


def import_robot(source: Path, output: Path, robot: str) -> None:
    output.mkdir()
    source = source / robot
    amp = source / "amp_20000/policy.onnx"
    metadata = {p.key: p.value for p in onnx.load(amp).metadata_props}
    names = metadata["joint_names"].split(",")
    xml_dir = ROOT / "assets/hunter_deploy/src/ec_description/robots" / robot / "xmls"
    joints = ET.parse(xml_dir / f"{robot}.xml").findall("./worldbody//joint")
    if [j.attrib["name"] for j in joints] != names:
        raise ValueError(f"{robot}: AMP joint order differs from training MJCF")
    shutil.copyfile(amp, output / "amp.onnx")

    actor_path = source / "actor.pt"
    actor = MotionActor(
        torch.load(actor_path, weights_only=True, map_location="cpu"), len(names)
    ).eval()
    dynamics = torch.load(
        source / "world_model.pt", weights_only=True, map_location="cpu"
    )["dynamics"]
    model_path = output / "mimic.onnx"
    sample = torch.zeros(1, actor.proprio + actor.goal)
    torch.onnx.export(
        actor,
        sample,
        model_path,
        input_names=["obs"],
        output_names=["actions"],
        opset_version=18,
        dynamo=False,
    )
    motors = json.loads((xml_dir / "motors.json").read_text())
    scale = dynamics["action_scale"].reshape(-1).numpy()
    offset = dynamics["action_offset"].reshape(-1).numpy()
    for vector in (scale, offset):
        if vector.shape != (len(names),) or not np.isfinite(vector).all():
            raise ValueError(f"{robot}: invalid action transform in world_model.pt")
    model = onnx.load(model_path)
    onnx.helper.set_model_props(
        model,
        {
            "robot": robot,
            "actor_sha256": hashlib.sha256(actor_path.read_bytes()).hexdigest(),
            "joint_names": ",".join(names),
            "default_joint_pos": ",".join(map(str, offset)),
            "action_scale": ",".join(map(str, scale)),
            "joint_stiffness": ",".join(str(motors[n]["stiffness"]) for n in names),
            "joint_damping": ",".join(str(motors[n]["damping"]) for n in names),
            "policy_dt": "0.02",
            "stand_height": str(ROBOTS[robot]),
            "reference_frames": "10",
            "reference_stride": "2",
        },
    )
    onnx.checker.check_model(model)
    onnx.save(model, model_path)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        for obs in (sample, torch.randn_like(sample), torch.randn_like(sample)):
            (actual,) = session.run(["actions"], {"obs": obs.numpy()})
            np.testing.assert_allclose(actual, actor(obs).numpy(), atol=2e-5, rtol=2e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(1)
    dest = ROOT / "assets/hunter_deploy/src/ec_controller/config/policy"
    with tempfile.TemporaryDirectory(dir=dest.parent) as temporary:
        for robot in ROBOTS:
            import_robot(args.source, Path(temporary) / robot, robot)
        for robot in ROBOTS:
            (dest / robot).mkdir(parents=True, exist_ok=True)
            for path in (Path(temporary) / robot).iterdir():
                path.replace(dest / robot / path.name)


if __name__ == "__main__":
    main()
