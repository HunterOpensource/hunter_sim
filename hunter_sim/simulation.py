"""Advance the free-base robot in MuJoCo without a ROS or hardware process."""

from collections.abc import Mapping
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from numpy.typing import NDArray

from .assets import DeployAssets, load_model
from .dances import Dance, DancePlayback
from .mocap import MocapTracking
from .policies import (
    POLICY_DT,
    AmpPolicy,
    MimicPolicy,
    StandTransition,
    rotation_matrix,
    stand_transition,
    yaw_quaternion,
)
from .rebocap import PoseFrame

DEFAULT_COMMAND_STEP = np.array((0.06, 0.05, 0.09))
# Forward, strafe (m/s) and yaw (rad/s). Reverse uses AMP's lower limit.
KEYBOARD_SPEED = np.array((1.6, AmpPolicy.MAX_LATERAL, 2.4))
KEYBOARD_ACCEL_STEP = KEYBOARD_SPEED * (POLICY_DT / 0.10)
KEYBOARD_BRAKE_STEP = KEYBOARD_SPEED * (POLICY_DT / 0.08)
PULL_STIFFNESS = 200.0  # N/m
PULL_DAMPING = 12.0  # N·s/m
MAX_PULL_FORCE = 110.0  # N


@dataclass
class Pull:
    body: int
    local_point: NDArray
    target_xy: NDArray


class Simulation:
    def __init__(self, assets: DeployAssets):
        self.assets = assets
        self.amp = AmpPolicy(assets)
        self.joint_names = self.amp.names
        self.mimic = MimicPolicy(assets, self.joint_names)
        # Keep the general tracker for live mocap and use the fine-tuned
        # tracker for library clips, including their return to standing.
        self.skills = (
            MimicPolicy(assets, self.joint_names, policy="skills")
            if assets.policy("skills").is_file()
            else self.mimic
        )
        self.model = load_model(assets, self.joint_names)
        self.data = mj.MjData(self.model)
        self.pelvis = self.model.body("pelvis").id
        self.floor = self.model.geom("floor").id
        self.robot_colliders = np.flatnonzero(self.model.geom_group == 3)
        base = self.model.joint("floating_base_joint").id
        root_index = self.model.jnt_qposadr[base]
        self.root = self.data.qpos[root_index : root_index + 7]
        self.joints = np.array([self.model.joint(name).id for name in self.joint_names])
        self.qpos = self.model.jnt_qposadr[self.joints]
        self.qvel = self.model.jnt_dofadr[self.joints]
        self.actuators = [self.model.actuator(name).id for name in self.joint_names]
        self.stand = self.amp.stand
        self.stand_height = float(
            self.amp.metadata.get("stand_height", self.mimic.stand_height)
        )
        self.hand_actuators: dict[str, int] = {}
        for i in range(self.model.nu):
            name = self.model.actuator(i).name
            if name.startswith(("left_hand_", "right_hand_")):
                self.hand_actuators[name] = i
        self.hand_ids = np.array(list(self.hand_actuators.values()), dtype=int)
        self.hand_qpos = self.model.jnt_qposadr[
            self.model.actuator_trnid[self.hand_ids, 0]
        ]
        self.rotation = self.data.xmat[self.pelvis].reshape(3, 3)
        self.angular_velocity = self.data.sensor("imu_ang_vel").data
        self.steps = round(POLICY_DT / self.model.opt.timestep)
        self.command = np.zeros(3)
        self.recoveries = 0
        self.mocap: MocapTracking | None = None
        self.mocap_return: StandTransition | None = None
        self.dance: DancePlayback | None = None
        self.pull: Pull | None = None
        self.pull_force = np.zeros(3)
        self.pull_strength = 0.0
        self.peak_pull_strength = 0.0
        self.pull_jacobian = np.empty((3, self.model.nv))
        self.reset()

    def set_hand_targets(self, targets: Mapping[str, float]) -> None:
        """Set named finger targets in radians on the simulation thread.

        Omitted joints retain their targets. Validate the entire update before
        writing any control, and clamp finite angles to the URDF travel limits.
        """
        ids = [self.hand_actuators[name] for name in targets]
        angles = np.asarray(list(targets.values()), dtype=float)
        if angles.shape != (len(ids),) or not np.isfinite(angles).all():
            raise ValueError("手指关节目标必须是有限的弧度值")
        lower, upper = self.model.actuator_ctrlrange[ids].T
        self.data.ctrl[ids] = np.clip(angles, lower, upper)

    def set_gains(self, kp: NDArray, kd: NDArray) -> None:
        self.model.actuator_gainprm[self.actuators, 0] = kp
        self.model.actuator_biasprm[self.actuators, 1] = -kp
        self.model.actuator_biasprm[self.actuators, 2] = -kd

    def reset(
        self, xy=(0.0, 0.0), orientation=(1.0, 0.0, 0.0, 0.0), *, keep_time=False
    ) -> None:
        timestamp = self.data.time
        self.end_pull()
        if not keep_time:
            self.peak_pull_strength = 0.0
        hand_targets = self.data.ctrl[self.hand_ids] if keep_time else 0.0
        mj.mj_resetData(self.model, self.data)
        self.data.ctrl[self.hand_ids] = hand_targets
        self.data.qpos[self.hand_qpos] = hand_targets
        if keep_time:
            self.data.time = timestamp
        self.root[:2] = xy
        self.root[2] = self.stand_height
        self.root[3:] = orientation
        self.data.qpos[self.qpos] = self.stand
        self.data.ctrl[self.actuators] = self.stand
        self.clear_motion()
        mj.mj_forward(self.model, self.data)

    def clear_motion(self) -> None:
        self.dance = None
        self.mocap = None
        self.mocap_return = None
        self.tracker = self.mimic
        self.command.fill(0)
        self.amp.reset()
        self.set_gains(self.amp.kp, self.amp.kd)

    def start_mocap(self, neutral: PoseFrame) -> None:
        self.stop_dance()
        self.tracker = self.mimic
        self.mocap = MocapTracking(
            self.model,
            self.joints,
            self.data.qpos[self.qpos],
            self.rotation,
            neutral,
            self.mimic.offsets,
        )
        self.mocap_return = None
        self.set_gains(self.mimic.kp, self.mimic.kd)

    def stop_mocap(self) -> None:
        tracking = self.mocap
        if tracking is not None:
            self.mocap = None
            current_heading = rotation_matrix(yaw_quaternion(self.rotation))
            standing_heading = rotation_matrix(yaw_quaternion(tracking.stand_rotation))
            standing_rotation = (
                current_heading @ standing_heading.T @ tracking.stand_rotation
            )
            self.mocap_return = stand_transition(
                self.data.qpos[self.qpos],
                self.rotation,
                tracking.stand,
                standing_rotation,
                2.0,
            )

    def start_dance(self, dance: Dance) -> None:
        playback = DancePlayback.load(dance, self)
        self.end_pull()
        self.clear_motion()
        self.dance = playback
        self.tracker = self.skills
        self.set_gains(self.tracker.kp, self.tracker.kd)

    def stop_dance(self) -> None:
        if self.dance is None:
            return
        # A completed clip with its own idle pose can hand off to AMP in place.
        # An early stop still needs the normal recovery, including during replay.
        motion = self.dance.motion
        if self.dance.dance.returns_to_idle and motion.index == len(motion.position):
            self.clear_motion()
            # Seed AMP's first observation with the last applied joint targets.
            self.amp.actions[:] = (
                self.data.ctrl[self.actuators] - self.amp.stand
            ) / self.amp.scale
            return
        replay = self.dance.dance.replay
        self.dance = None
        heading = yaw_quaternion(self.rotation)
        if replay:
            self.reset(self.root[:2].copy(), heading, keep_time=True)
        else:
            self.mocap_return = stand_transition(
                self.data.qpos[self.qpos],
                self.rotation,
                self.stand,
                rotation_matrix(heading),
                1.2,
            )

    def replay_dance_frame(self, playback: DancePlayback) -> None:
        motion = playback.motion
        index = motion.index
        self.root[:3] = playback.translation[index]
        mj.mju_mat2Quat(self.root[3:], motion.rotation[index].ravel())
        self.data.qpos[self.qpos] = motion.position[index]
        self.data.ctrl[self.actuators] = motion.position[index]
        self.data.qpos[self.hand_qpos] = self.data.ctrl[self.hand_ids]
        if (
            index < playback.intro_frames
            or index >= playback.intro_frames + playback.dance.frames
        ):
            # Ground the interpolated transition as support changes from hands to feet.
            mj.mj_kinematics(self.model, self.data)
            gap = min(
                mj.mj_geomDistance(self.model, self.data, self.floor, geom, 5.0, None)
                for geom in self.robot_colliders
            )
            self.root[2] += 0.001 - gap
        self.data.qvel.fill(0)
        self.data.time += POLICY_DT
        mj.mj_forward(self.model, self.data)
        motion.index += 1
        if motion.index == len(motion.position):
            self.stop_dance()

    def start_pull(self, body: int, point: NDArray) -> None:
        self.end_pull()
        local = self.data.xmat[body].reshape(3, 3).T @ (point - self.data.xpos[body])
        self.pull = Pull(body, local, point[:2].copy())
        self.peak_pull_strength = 0.0

    def move_pull(self, delta_xy: NDArray) -> None:
        if self.pull is not None:
            self.pull.target_xy += delta_xy

    def end_pull(self) -> None:
        if self.pull is not None:
            self.data.xfrc_applied[self.pull.body] = 0.0
            self.pull = None
        self.pull_force.fill(0)
        self.pull_strength = 0.0

    def pull_point(self) -> NDArray | None:
        if self.pull is None:
            return None
        body = self.pull.body
        return (
            self.data.xpos[body]
            + self.data.xmat[body].reshape(3, 3) @ self.pull.local_point
        )

    def apply_pull(self) -> None:
        if self.pull is None:
            return
        point = self.pull_point()
        body = self.pull.body
        mj.mj_jac(self.model, self.data, self.pull_jacobian, None, point, body)
        velocity_xy = self.pull_jacobian[:2] @ self.data.qvel
        self.pull_force[:2] = (
            PULL_STIFFNESS * (self.pull.target_xy - point[:2])
            - PULL_DAMPING * velocity_xy
        )
        magnitude = float(np.linalg.norm(self.pull_force))
        if magnitude > MAX_PULL_FORCE:
            self.pull_force *= MAX_PULL_FORCE / magnitude
        self.pull_strength = min(magnitude, MAX_PULL_FORCE)
        self.peak_pull_strength = max(self.peak_pull_strength, self.pull_strength)

        # xfrc_applied is expressed at the center of mass. Add the moment of the
        # force about that point so the pull acts at the selected surface point.
        wrench = self.data.xfrc_applied[body]
        wrench[:3] = self.pull_force
        wrench[3:] = np.cross(point - self.data.xipos[body], self.pull_force)

    def step(
        self,
        command: NDArray,
        frame: PoseFrame | None = None,
        *,
        now: float | None = None,
        keyboard: bool = False,
        quick_stop: bool = False,
    ) -> None:
        if frame is None:
            self.stop_mocap()
        dance = self.dance
        if dance is not None and dance.translation is not None:
            self.replay_dance_frame(dance)
            return
        plan = self.mocap_return
        reference = None
        if dance is not None:
            reference = dance.motion.reference(self.tracker.offsets)
            dance.motion.index += 1
        elif self.mocap is not None and frame is not None:
            reference = self.mocap.reference(
                frame, frame.received_at if now is None else now
            )
        elif plan is not None:
            reference = plan.reference(self.tracker.offsets)
            plan.index += 1

        position, velocity = self.data.qpos[self.qpos], self.data.qvel[self.qvel]
        if reference is None:
            command = np.clip(command, self.amp.COMMAND_MIN, self.amp.COMMAND_MAX)
            if quick_stop:
                # Zero the policy request, leaving momentum and contacts to MuJoCo.
                self.command.fill(0)
            else:
                limit = DEFAULT_COMMAND_STEP
                if keyboard:
                    limit = np.where(
                        command == 0, KEYBOARD_BRAKE_STEP, KEYBOARD_ACCEL_STEP
                    )
                self.command += np.clip(command - self.command, -limit, limit)
            target = self.amp.target(
                position,
                velocity,
                self.angular_velocity,
                -self.rotation[2],
                self.command,
            )
        else:
            target = self.tracker.target(
                reference,
                position,
                velocity,
                self.rotation,
                self.angular_velocity,
                self.data.ctrl[self.actuators],
            )
            if self.mocap is not None:
                self.mocap.apply_arm_targets(self.data, self.tracker.kp, target)

        if np.isfinite(target).all():
            self.data.ctrl[self.actuators] = target
            self.apply_pull()
            mj.mj_step(self.model, self.data, nstep=self.steps)
            mj.mj_forward(self.model, self.data)
            upright = self.root[2] >= 0.36 and self.rotation[2, 2] >= 0.43
            if upright or (
                dance is not None and dance.matches_pose(self.root[2], self.rotation)
            ):
                if dance is not None and dance.motion.index == len(
                    dance.motion.position
                ):
                    self.stop_dance()
                elif plan is not None and plan.index >= len(plan.position):
                    self.clear_motion()
                return

        xy = np.nan_to_num(self.root[:2].copy(), posinf=0.0, neginf=0.0)
        self.reset(xy, yaw_quaternion(self.rotation), keep_time=True)
        self.recoveries += 1
