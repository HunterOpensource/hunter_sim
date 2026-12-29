"""Hunter130 ONNX policies for walking and motion tracking."""

from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from .assets import DeployAssets

POLICY_DT = 0.02


def cpu_session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


def rotation_matrix(quaternion: NDArray) -> NDArray:
    matrix = np.empty(9, dtype=np.float64)
    mj.mju_quat2Mat(matrix, quaternion)
    return matrix.reshape(3, 3)


def yaw_quaternion(rotation: NDArray) -> NDArray:
    half_yaw = 0.5 * np.arctan2(rotation[1, 0], rotation[0, 0])
    return np.array((np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)))


class JointPolicy:
    def __init__(self, path: Path):
        self.session = cpu_session(path)
        self.metadata = self.session.get_modelmeta().custom_metadata_map
        self.names = tuple(self.metadata["joint_names"].split(","))
        if not all(self.names) or len(self.names) != len(set(self.names)):
            raise ValueError(f"{path} 的策略关节名缺失或重复")
        self.stand = self.joint_vector("default_joint_pos")
        self.scale = self.joint_vector("action_scale")
        self.kp = self.joint_vector("joint_stiffness")
        self.kd = self.joint_vector("joint_damping")
        if (self.scale <= 0).any():
            raise ValueError(f"{path} 的动作缩放必须为正")

    def joint_vector(self, key: str) -> NDArray:
        values = np.array(self.metadata[key].split(","), dtype=np.float64)
        if len(values) != len(self.names) or not np.isfinite(values).all():
            raise ValueError(f"策略参数 {key} 与关节列表不匹配")
        return values

    def check_io(self, width: int) -> None:
        (inp,) = self.session.get_inputs()
        (out,) = self.session.get_outputs()
        if (
            inp.name != "obs"
            or out.name != "actions"
            or inp.shape[1:] != [width]
            or out.shape[1:] != [len(self.names)]
            or inp.type != "tensor(float)"
            or out.type != "tensor(float)"
        ):
            raise ValueError("策略 ONNX 的输入或输出与关节及观测配置不一致")


class AmpPolicy(JointPolicy):
    # Final command_vel.velocity_stages entry shared by the Hunter AMP tasks.
    # Body-frame vx, vy in m/s and yaw rate in rad/s.
    MAX_FORWARD = 2.0
    MAX_REVERSE = 1.0
    MAX_LATERAL = 1.0
    MAX_YAW = 3.0
    COMMAND_MIN = (-MAX_REVERSE, -MAX_LATERAL, -MAX_YAW)
    COMMAND_MAX = (MAX_FORWARD, MAX_LATERAL, MAX_YAW)

    def __init__(self, assets: DeployAssets):
        super().__init__(assets.policy("amp"))
        if self.metadata.get("robot", assets.body_robot) != assets.body_robot:
            raise ValueError(f"{assets.label} 的 AMP 策略型号不匹配")
        clip = self.metadata.get("clip_actions")
        self.clip_actions = float(clip) if clip is not None else None
        if self.clip_actions is not None and not (
            np.isfinite(self.clip_actions) and self.clip_actions > 0
        ):
            raise ValueError("AMP 动作限幅必须是有限正数")
        if (
            self.metadata["observation_names"]
            != "base_ang_vel,projected_gravity,command,joint_pos,joint_vel,actions"
        ):
            raise ValueError("AMP 观测顺序与行走控制器不匹配")
        self.history = np.zeros((4, 9 + 3 * len(self.names)), dtype=np.float32)
        self.check_io(self.history.size)
        self.reset()

    def reset(self) -> None:
        self.actions = np.zeros(len(self.names), dtype=np.float32)
        self.fresh = True

    def target(
        self,
        position: NDArray,
        velocity: NDArray,
        gyro: NDArray,
        gravity: NDArray,
        command: NDArray,
    ) -> NDArray:
        frame = np.concatenate(
            (gyro, gravity, command, position - self.stand, velocity, self.actions)
        )
        if self.fresh:
            self.history[:] = frame
            self.fresh = False
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = frame
        (output,) = self.session.run(["actions"], {"obs": self.history.reshape(1, -1)})
        self.actions = output[0]
        # The next observation contains the action applied by the training environment.
        limit = self.clip_actions
        if limit is not None and np.isfinite(self.actions).all():
            np.clip(self.actions, -limit, limit, out=self.actions)
        return self.stand + self.scale * self.actions


@dataclass
class StandTransition:
    position: NDArray
    velocity: NDArray
    rotation: NDArray
    index: int = 0

    def reference(self, offsets: NDArray, translation: NDArray | None = None):
        indices = np.minimum(self.index + offsets, len(self.position) - 1)
        # A standalone return to standing has no commanded base displacement.
        path = translation[indices] if translation is not None else np.zeros((len(indices), 3))
        return self.position[indices], self.velocity[indices], self.rotation[indices], path


def stand_transition(
    position: NDArray,
    rotation: NDArray,
    target: NDArray,
    target_rotation: NDArray,
    duration: float,
) -> StandTransition:
    frames = round(duration / POLICY_DT)
    weight = np.arange(frames) / frames
    blend = weight * weight * (3 - 2 * weight)
    rate = 6 * weight * (1 - weight) / duration
    delta = target - position
    quaternions = np.empty((2, 4))
    mj.mju_mat2Quat(quaternions[0], rotation.ravel())
    mj.mju_mat2Quat(quaternions[1], target_rotation.ravel())
    angular_delta = np.empty(3)
    mj.mju_subQuat(angular_delta, quaternions[1], quaternions[0])
    rotations = []
    for fraction in blend:
        quat = quaternions[0].copy()
        mj.mju_quatIntegrate(quat, angular_delta, fraction)
        rotations.append(rotation_matrix(quat))
    return StandTransition(
        position + blend[:, None] * delta, rate[:, None] * delta, np.stack(rotations)
    )


class MimicPolicy(JointPolicy):
    """Ten references at 50 Hz, sampled every five frames for clips or two for VMC."""

    def __init__(self, assets: DeployAssets, names: tuple[str, ...], *, live=False):
        super().__init__(assets.policy("mocap" if live else "mimic"))
        if self.names != names or self.metadata["robot"] != assets.body_robot:
            raise ValueError(f"{assets.label} 的行走与动捕策略型号或关节顺序不一致")
        frames = int(self.metadata["reference_frames"])
        stride = 2 if live else 5
        self.offsets = np.arange(10) * stride
        if (
            float(self.metadata["policy_dt"]) != POLICY_DT
            or frames != 10
            or int(self.metadata["reference_stride"]) != stride
            or int(self.metadata["goal_frame_stride"]) != stride
            or not np.array_equal(
                self.offsets, [float(v) for v in self.metadata["goal_frame_offsets"].split(",")]
            )
            or self.metadata["requires_odometry"] != "false"
            or self.metadata["goal_terms"] != "command,motion_anchor_pos_ref,motion_anchor_ori_b"
        ):
            raise ValueError(f"SuperMimic s{stride} 需要 50 Hz 的 10 帧无里程计参考动作")
        count = len(names)
        self.check_io(6 + 3 * count + frames * (2 * count + 3 + 6))

    def target(
        self,
        reference: tuple[NDArray, NDArray, NDArray, NDArray],
        position: NDArray,
        velocity: NDArray,
        rotation: NDArray,
        angular: NDArray,
        previous_target: NDArray,
    ) -> NDArray:
        joint_position, joint_velocity, base_rotation, base_position = reference
        joint_reference = np.concatenate((joint_position, joint_velocity), axis=1)
        # Training uses the first reference pelvis frame, without robot odometry.
        relative_position = (base_position - base_position[0]) @ base_rotation[0]
        relative_rotation = rotation.T @ base_rotation
        observation = np.concatenate(
            (
                -rotation[2],
                angular,
                position - self.stand,
                velocity,
                (previous_target - self.stand) / self.scale,
                joint_reference.ravel(),
                relative_position.ravel(),
                relative_rotation[:, :, :2].ravel(),
            )
        ).astype(np.float32)
        (output,) = self.session.run(["actions"], {"obs": observation[None, :]})
        return self.stand + self.scale * output[0]
