"""Load a robot and its actuators into the demonstration scene."""

import json
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np

from .dexhand import DEXHAND_ROBOT, mount_hands

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEPLOY = PROJECT_ROOT / "assets/hunter_deploy"
DEFAULT_ROBOT = "hunter130s"
BODY_LABELS = {
    "hunter130s": "Hunter130S",
    "hunter130_25dof": "Hunter130 · 25 自由度",
    "hunter130_29dof": "Hunter130 · 29 自由度",
}

ROBOT_LABELS = {
    **BODY_LABELS,
    DEXHAND_ROBOT: "Hunter130S · 灵巧手",
}


@dataclass(frozen=True)
class DeployAssets:
    root: Path
    robot: str = DEFAULT_ROBOT

    @property
    def label(self) -> str:
        return ROBOT_LABELS[self.robot]

    @property
    def body_robot(self) -> str:
        return "hunter130s" if self.robot == DEXHAND_ROBOT else self.robot

    @property
    def robot_xml(self) -> Path:
        robots = self.root / "src/ec_description/robots"
        return robots / self.body_robot / "xmls" / f"{self.body_robot}.xml"

    def policy(self, name: str) -> Path:
        return (
            self.root
            / "src/ec_controller/config/policy"
            / self.body_robot
            / f"{name}.onnx"
        )


def load_model(assets: DeployAssets, joint_names: tuple[str, ...]) -> mj.MjModel:
    motors = json.loads(assets.robot_xml.with_name("motors.json").read_text())
    spec = mj.MjSpec.from_file(str(assets.robot_xml))
    hinges = {
        joint.name: joint
        for joint in spec.joints
        if joint.type == mj.mjtJoint.mjJNT_HINGE
    }
    if (
        len(joint_names) != (25 if assets.robot == "hunter130_25dof" else 29)
        or set(joint_names) != hinges.keys()
        or hinges.keys() != motors.keys()
    ):
        raise ValueError(f"{assets.label} 模型、电机参数与策略的关节不匹配")

    spec.option.timestep = 0.005
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.iterations = 10
    spec.option.ls_iterations = 20
    for name in joint_names:
        motor = motors[name]
        joint = hinges[name]
        joint.armature = motor["armature"]
        limit = motor["effort"]
        joint.actfrclimited = True
        joint.actfrcrange = (-limit, limit)
        actuator = spec.add_actuator(
            name=name, trntype=mj.mjtTrn.mjTRN_JOINT, target=name
        )
        actuator.set_to_position(motor["stiffness"], motor["damping"])
        actuator.forcelimited = True
        actuator.forcerange = (-limit, limit)

    # AMP applies these mesh-foot contact settings when it loads Hunter130.
    for geom in spec.geoms:
        if geom.name in ("left_foot_collision", "right_foot_collision"):
            geom.condim = 3
            geom.priority = 1

    style_robot(spec)
    if assets.robot == DEXHAND_ROBOT:
        mount_hands(spec)
    add_studio(spec)
    return spec.compile()


def style_robot(spec: mj.MjSpec) -> None:
    shell = spec.add_material(
        name="shell", rgba=(0.75, 0.80, 0.86, 1), specular=0.30, shininess=0.40
    )
    joint = spec.add_material(
        name="joint", rgba=(0.24, 0.30, 0.38, 1), specular=0.4, shininess=0.52
    )
    trim = spec.add_material(
        name="trim", rgba=(0.54, 0.29, 0.18, 1), specular=0.4, shininess=0.40
    )
    joint_surfaces = (
        "hip_pitch",
        "hip_yaw",
        "ankle_pitch",
        "shoulder_roll",
        "wrist_pitch",
        "waist_yaw",
    )
    for geom in spec.geoms:
        if geom.group != 2:
            continue
        if "wrist_roll" in geom.name or "waist_roll" in geom.name:
            material = trim
        elif any(part in geom.name for part in joint_surfaces):
            material = joint
        else:
            material = shell
        geom.material = material.name
        geom.rgba = material.rgba


def add_studio(spec: mj.MjSpec) -> None:
    spec.stat.extent = 2.4
    spec.stat.center = (0, 0, 0.6)
    spec.visual.global_.fovy = 36
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.visual.quality.offsamples = 2
    spec.visual.quality.shadowsize = 2048
    spec.visual.map.znear = 0.012
    spec.visual.map.shadowclip = 0.65
    spec.visual.map.fogstart = 2.3
    spec.visual.map.fogend = 10.0
    spec.visual.rgba.fog = (0.10, 0.13, 0.18, 1)
    spec.visual.headlight.ambient = (0.36, 0.36, 0.40)
    spec.visual.headlight.diffuse = (0.27, 0.28, 0.31)
    spec.visual.headlight.specular = (0.10, 0.10, 0.12)

    spec.add_texture(
        name="studio_sky",
        type=mj.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
        width=128,
        height=512,
        rgb1=(0.18, 0.23, 0.30),
        rgb2=(0.09, 0.12, 0.17),
    )
    tile = np.empty((128, 128, 3), dtype=np.uint8)
    tile[:] = (42, 52, 66)
    tile[::32, :, :] = tile[:, ::32, :] = (47, 58, 73)
    tile[:2, :, :] = tile[:, :2, :] = (59, 73, 91)
    grid = spec.add_texture(
        name="studio_grid",
        type=mj.mjtTexture.mjTEXTURE_2D,
        width=128,
        height=128,
        nchannel=3,
        data=tile.flatten(),
    )
    floor = spec.add_material(
        name="studio_floor", texuniform=True, texrepeat=(1, 1), specular=0.12
    )
    floor.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = grid.name
    spec.worldbody.add_geom(
        name="floor",
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=(0, 0, 0.06),
        material=floor.name,
        condim=3,
        friction=(0.8, 0.005, 0.0001),
    )

    # Low-profile lines mark the starting point without participating in contacts.
    radius = 0.77
    for segment in range(48):
        start = 2 * np.pi * segment / 48
        end = start + 2 * np.pi * 0.70 / 48
        color = (0.67, 0.41, 0.26, 1) if segment % 12 == 0 else (0.25, 0.32, 0.42, 1)
        spec.worldbody.add_geom(
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            size=(0.0035, 0, 0),
            fromto=(
                radius * np.cos(start),
                radius * np.sin(start),
                0.003,
                radius * np.cos(end),
                radius * np.sin(end),
                0.003,
            ),
            rgba=color,
            contype=0,
            conaffinity=0,
            density=0,
        )

    sun = mj.mjtLightType.mjLIGHT_DIRECTIONAL
    spec.worldbody.add_light(
        name="key",
        type=sun,
        dir=(-0.48, 0.42, -1),
        diffuse=(0.46, 0.42, 0.39),
        specular=(0.41, 0.38, 0.36),
        castshadow=False,
    )
    spec.worldbody.add_light(
        name="shadow_fill",
        type=sun,
        pos=(2.8, -3.0, 4.5),
        dir=(-0.48, 0.42, -1),
        diffuse=(0.26, 0.24, 0.21),
        specular=(0, 0, 0),
        castshadow=True,
    )
    spec.worldbody.add_light(
        name="rim",
        type=sun,
        pos=(-2, 2.4, 2.5),
        dir=(0.60, -0.70, -1),
        diffuse=(0.29, 0.37, 0.49),
        specular=(0.32, 0.39, 0.50),
        castshadow=False,
    )
