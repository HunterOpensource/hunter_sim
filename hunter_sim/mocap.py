"""Retarget calibrated VMC poses to the Hunter130 motion policy."""

from collections import deque
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from numpy.typing import NDArray

from .policies import POLICY_DT, rotation_matrix, yaw_quaternion
from .rebocap import FRAME_TIMEOUT, ROOT, SIDES, PoseFrame

# Unity (right, up, forward) to MuJoCo (forward, left, up).
UNITY_TO_MUJOCO = np.array(((0, 0, 1), (-1, 0, 0), (0, 1, 0)))
NEUTRAL = (1.0, 0.0, 0.0, 0.0)
BUFFER_MARGIN = 0.10  # Seconds beyond the policy's last reference slot.
POSE_SMOOTHING = 0.07
HANDS = tuple(side + "Hand" for side in SIDES)
ARM_BONES = tuple(
    side + bone for side in SIDES for bone in ("UpperArm", "LowerArm", "Hand")
)
PARENTS = {"Hips": ROOT, "Spine": "Hips", "Chest": "Spine", "UpperChest": "Chest"}
BODY_LINKS = {
    "UpperLeg": "hip_yaw",
    "LowerLeg": "knee",
    "Foot": "ankle_roll",
    "UpperArm": "shoulder_yaw",
    "LowerArm": "elbow",
    "Hand": "wrist_roll",
}
TARGETS = [("UpperChest", "torso_link")]
for side in SIDES:
    PARENTS.update(
        {
            side + "UpperLeg": "Hips",
            side + "LowerLeg": side + "UpperLeg",
            side + "Foot": side + "LowerLeg",
            side + "Shoulder": "UpperChest",
            side + "UpperArm": side + "Shoulder",
            side + "LowerArm": side + "UpperArm",
            side + "Hand": side + "LowerArm",
        }
    )
    TARGETS.extend(
        (side + bone, f"{side.lower()}_{link}_link")
        for bone, link in BODY_LINKS.items()
    )
TRACKED_BONES = ("Hips", *(bone for bone, _ in TARGETS))
ARM_TARGETS = tuple(
    [
        i
        for i, bone in enumerate(TRACKED_BONES[1:])
        if bone in ARM_BONES and bone.startswith(side)
    ]
    for side in SIDES
)


def has_hand_positions(frame: PoseFrame) -> bool:
    return all(name in frame.positions for name in ARM_BONES) and all(
        0.03 <= np.linalg.norm(frame.positions[side + bone]) <= 1.0
        for side in SIDES
        for bone in ("LowerArm", "Hand")
    )


def skeleton_pose(frame: PoseFrame) -> tuple[dict[str, NDArray], dict[str, NDArray]]:
    axes = {
        ROOT: UNITY_TO_MUJOCO
        @ rotation_matrix(np.array(frame.rotations.get(ROOT, NEUTRAL)))
        @ UNITY_TO_MUJOCO.T
    }
    points = {ROOT: np.zeros(3)}
    for bone, parent in PARENTS.items():
        quaternion = np.array(frame.rotations.get(bone, NEUTRAL))
        axes[bone] = (
            axes[parent]
            @ UNITY_TO_MUJOCO
            @ rotation_matrix(quaternion)
            @ UNITY_TO_MUJOCO.T
        )
        offset = UNITY_TO_MUJOCO @ frame.positions.get(bone, (0.0, 0.0, 0.0))
        points[bone] = points[parent] + axes[parent] @ offset
    return axes, points


def segment_distance(point: NDArray, start: NDArray, end: NDArray) -> float:
    segment = end - start
    fraction = (point - start) @ segment / max(segment @ segment, 1e-9)
    return float(np.linalg.norm(point - start - np.clip(fraction, 0, 1) * segment))


class HandTracking:
    """Keep hand positions and nearby body surfaces consistent across proportions."""

    def __init__(
        self,
        model: mj.MjModel,
        data: mj.MjData,
        joints: NDArray,
        axes: dict[str, NDArray],
        points: dict[str, NDArray],
        hand_links: list[str],
    ):
        self.model = model
        self.torso = model.body("torso_link").id
        self.wrists = [model.body(link).id for link in hand_links]
        arm_joints = []
        for i, joint in enumerate(joints):
            side, name = model.joint(joint).name.split("_", 1)
            if name.startswith(("shoulder_", "elbow_", "wrist_")):
                arm_joints.append((i, SIDES.index(side.capitalize())))
        self.arm_columns, self.arm_sides = np.array(arm_joints).T
        self.arm_dofs = model.jnt_dofadr[joints[self.arm_columns]]
        self.arm_matrix = np.ix_(self.arm_columns, self.arm_columns)
        self.point_jacobian = np.empty((3, model.nv))
        self.other_jacobian = np.empty_like(self.point_jacobian)
        self.segment = np.empty(6)
        self.closest = np.empty(6)
        self.palm_offsets = model.body_ipos[self.wrists].copy()
        wrist_axes = data.xmat[self.wrists].reshape(-1, 3, 3)
        palms = (
            data.xpos[self.wrists] + (wrist_axes @ self.palm_offsets[..., None])[..., 0]
        )
        torso_axes = data.xmat[self.torso].reshape(3, 3)
        robot_neutral = (palms - data.xpos[self.torso]) @ torso_axes

        shoulder, elbow, wrist = (
            np.array([points[name] for name in ARM_BONES])
            .reshape(2, 3, 3)
            .transpose(1, 0, 2)
        )
        forearm = wrist - elbow
        forearm_length = np.linalg.norm(forearm, axis=1)
        arm_length = forearm_length + np.linalg.norm(elbow - shoulder, axis=1)
        self.palm_radius = 0.13 * forearm_length
        self.human_offsets = (
            np.stack([axes[name].T for name in HANDS]) @ (0.37 * forearm)[..., None]
        )
        self.shoulder_width = float(np.linalg.norm(shoulder[0] - shoulder[1]))

        shoulders = [
            model.body(side.lower() + "_shoulder_pitch_link").id for side in SIDES
        ]
        self.robot_shoulders = (
            data.xpos[shoulders].mean(axis=0) - data.xpos[self.torso]
        ) @ torso_axes
        elbows = [model.body(side.lower() + "_elbow_link").id for side in SIDES]
        robot_length = np.linalg.norm(
            data.xpos[elbows] - data.xpos[shoulders], axis=1
        ) + np.linalg.norm(data.xpos[self.wrists] - data.xpos[elbows], axis=1)
        self.scale = robot_length / arm_length
        human_neutral, self.neutral_gaps = self.landmarks(axes, points)
        self.neutral_offset = (
            robot_neutral - self.robot_shoulders - self.scale[:, None] * human_neutral
        )

        palms = [model.geom(link + "_collision").id for link in hand_links]
        self.contact_geoms = [(palms[0], (palms[1],))]
        for i, side in enumerate(SIDES):
            same = side.lower()
            opposite = SIDES[1 - i].lower()
            self.contact_geoms.extend(
                (palms[i], tuple(model.geom(name).id for name in surface))
                for surface in (
                    ("torso_link_collision",),
                    ("pelvis_collision", same + "_hip_roll_link_collision"),
                    (
                        opposite + "_elbow_link_collision",
                        opposite + "_wrist_roll_link_collision",
                    ),
                    (same + "_hip_yaw_link_collision",),
                )
            )

    def landmarks(
        self, axes: dict[str, NDArray], points: dict[str, NDArray]
    ) -> tuple[NDArray, NDArray]:
        palms = (
            np.stack([points[name] for name in HANDS])
            + (np.stack([axes[name] for name in HANDS]) @ self.human_offsets)[..., 0]
        )
        shoulders = (points["LeftUpperArm"] + points["RightUpperArm"]) / 2
        torso_axes = axes["UpperChest"]
        segment_radii = self.shoulder_width * np.array((0.25, 0.26, 0.10, 0.18))
        # The chest is wider between the shoulders than it is front to back.
        chest_scale = np.array((1.0, 0.62, 1.0))
        chest_bottom = 0.85 * (points["Spine"] - shoulders) @ torso_axes * chest_scale
        hip_top = points["Hips"] + 0.65 * (points["Spine"] - points["Hips"])
        gaps = [np.linalg.norm(palms[0] - palms[1]) - self.palm_radius.sum()]
        for i, side in enumerate(SIDES):
            other = SIDES[1 - i]
            chest_distance = segment_distance(
                (palms[i] - shoulders) @ torso_axes * chest_scale,
                chest_bottom,
                np.zeros(3),
            )
            thigh = points[side + "UpperLeg"]
            knee = points[side + "LowerLeg"]
            distances = np.array(
                (
                    chest_distance,
                    segment_distance(palms[i], points["Hips"], hip_top),
                    segment_distance(
                        palms[i], points[other + "LowerArm"], points[other + "Hand"]
                    ),
                    segment_distance(palms[i], thigh + 0.18 * (knee - thigh), knee),
                )
            )
            gaps.extend(distances - segment_radii - self.palm_radius[i])
        return (palms - shoulders) @ torso_axes, np.array(gaps)

    def goals(self, axes: dict[str, NDArray], points: dict[str, NDArray]):
        palms, gaps = self.landmarks(axes, points)
        # Only reinforce a close approach that developed after calibration.
        proximity = np.clip((0.045 - gaps) / 0.035, 0, 1)
        closing = np.clip((self.neutral_gaps - gaps - 0.008) / 0.03, 0, 1)
        strength = proximity * closing
        body_strength = strength[1:].reshape(2, 4)
        # A contact between hands or with the opposite forearm involves both arms.
        shared = max(strength[0], body_strength[:, 2].max())
        influence = np.maximum(shared, body_strength.max(axis=1))
        positions = (
            self.robot_shoulders
            + self.scale[:, None] * palms
            + (1 - influence[:, None]) * self.neutral_offset
        )
        contacts = [
            (pair, 0.002 + max(gap - 0.012, 0.0) * self.scale.mean(), weight)
            for pair, gap, weight in zip(self.contact_geoms, gaps, strength)
            if weight > 0.02
        ]
        return positions, contacts, influence

    def add_tasks(
        self, data: mj.MjData, positions, contacts, matrix: NDArray, rhs: NDArray
    ) -> None:
        torso_axes = data.xmat[self.torso].reshape(3, 3)
        goals = data.xpos[self.torso] + positions @ torso_axes.T
        for wrist, offset, goal in zip(self.wrists, self.palm_offsets, goals):
            palm = data.xpos[wrist] + data.xmat[wrist].reshape(3, 3) @ offset
            mj.mj_jac(self.model, data, self.point_jacobian, None, palm, wrist)
            jacobian = 5.0 * self.point_jacobian[:, self.arm_dofs]
            matrix[self.arm_matrix] += jacobian.T @ jacobian
            rhs[self.arm_columns] += jacobian.T @ (5.0 * (goal - palm))

        for (first, surface), goal, weight in contacts:
            distance = 0.45
            second = None
            for geom in surface:
                gap = mj.mj_geomDistance(
                    self.model, data, first, geom, 0.45, self.segment
                )
                if gap < distance:
                    distance = gap
                    second = geom
                    self.closest[:] = self.segment
            if second is None:
                continue
            start, end = self.closest.reshape(2, 3)
            direction = end - start
            length = np.linalg.norm(direction)
            if length < 1e-6:
                continue
            normal = np.copysign(1.0, distance) * direction / length
            mj.mj_jac(
                self.model,
                data,
                self.point_jacobian,
                None,
                start,
                self.model.geom_bodyid[first],
            )
            mj.mj_jac(
                self.model,
                data,
                self.other_jacobian,
                None,
                end,
                self.model.geom_bodyid[second],
            )
            weight *= 25.0
            jacobian = weight * (
                normal @ (self.other_jacobian - self.point_jacobian)[:, self.arm_dofs]
            )
            matrix[self.arm_matrix] += np.outer(jacobian, jacobian)
            rhs[self.arm_columns] += jacobian * weight * (goal - distance)


@dataclass(frozen=True)
class MotionSample:
    time: float
    position: NDArray
    quaternion: NDArray
    contact_blend: NDArray
    translation: NDArray


def pelvis_position(frame: PoseFrame, points: dict[str, NDArray]) -> NDArray | None:
    # VMC reports Hips relative to the avatar root. Both are in metres.
    if "Hips" not in frame.positions and ROOT not in frame.positions:
        return None
    return points["Hips"] + UNITY_TO_MUJOCO @ frame.positions.get(ROOT, (0., 0., 0.))


class MocapTracking:
    def __init__(
        self,
        model: mj.MjModel,
        joints: NDArray,
        position: NDArray,
        rotation: NDArray,
        neutral: PoseFrame,
        offsets: NDArray,
    ):
        self.model = model
        self.kinematics = mj.MjData(model)
        self.qpos = model.jnt_qposadr[joints]
        self.qvel = model.jnt_dofadr[joints]
        self.lower, self.upper = model.jnt_range[joints].T
        self.stand = position.clip(self.lower, self.upper)
        self.stand_rotation = rotation.copy()
        # On Hunter130, the hand is part of the wrist roll link.
        hand_links = [link for bone, link in TARGETS if bone in HANDS]
        self.bodies = [model.body(link).id for _, link in TARGETS]
        root = model.joint("floating_base_joint").qposadr[0]
        self.kinematics.qpos[root + 3 : root + 7] = NEUTRAL
        self.kinematics.qpos[self.qpos] = self.stand
        mj.mj_kinematics(model, self.kinematics)
        self.stand_axes = self.kinematics.xmat[self.bodies].reshape(-1, 3, 3)
        self.jacobian = np.empty((3, model.nv))
        self.damping = 0.04 * np.eye(len(joints))

        axes, points = skeleton_pose(neutral)
        self.neutral = np.stack([axes[name] for name in TRACKED_BONES])
        self.hands = None
        if has_hand_positions(neutral):
            self.hands = HandTracking(
                model, self.kinematics, joints, axes, points, hand_links
            )
        self.capture_heading = rotation_matrix(yaw_quaternion(self.neutral[0]))
        self.capture_to_robot = self.stand_rotation @ self.capture_heading.T
        self.last_pelvis = pelvis_position(neutral, points)
        self.translation_goal = np.zeros(3)
        self.goal_position = self.stand.copy()
        self.goal_quaternion = np.empty(4)
        mj.mju_mat2Quat(self.goal_quaternion, self.stand_rotation.ravel())
        self.position = self.stand.copy()
        self.quaternion = self.goal_quaternion.copy()
        self.contact_goal = np.zeros(len(SIDES))
        self.contact_blend = np.zeros(len(SIDES))
        self.reference_times = offsets * POLICY_DT
        self.delay = float(self.reference_times[-1] + BUFFER_MARGIN)
        self.buffering = True
        self.samples = deque(
            [
                MotionSample(
                    neutral.received_at,
                    self.position,
                    self.quaternion,
                    self.contact_blend,
                    np.zeros(3),
                )
            ]
        )

    def update_goals(self, frame: PoseFrame, dt: float) -> None:
        axes, points = skeleton_pose(frame)
        pelvis = pelvis_position(frame, points)
        if pelvis is not None and self.last_pelvis is not None:
            movement = pelvis - self.last_pelvis
            # Ignore capture-origin jumps instead of commanding a sudden step.
            if np.linalg.norm(movement) <= 5.0 * dt:
                self.translation_goal += self.capture_to_robot @ movement
        self.last_pelvis = pelvis
        rotations = np.stack([axes[name] for name in TRACKED_BONES])
        delta = (
            self.capture_heading.T
            @ (rotations @ self.neutral.mT)
            @ self.capture_heading
        )
        mj.mju_mat2Quat(self.goal_quaternion, (self.stand_rotation @ delta[0]).ravel())
        goals = delta[0].T @ delta[1:] @ self.stand_axes
        palms, contacts = (None, ())
        self.contact_goal.fill(0)
        if self.hands is not None and has_hand_positions(frame):
            palms, contacts, self.contact_goal = self.hands.goals(axes, points)

        # Body rotation tasks use the model's actual hinge axes and rest offsets.
        count = len(self.bodies)
        error = np.empty((count, 3))
        jacobian = np.empty((count, 3, len(self.qvel)))
        quaternion = np.empty(4)
        qpos = self.goal_position
        rotation_weight = np.ones((count, 1))
        for indices, strength in zip(ARM_TARGETS, self.contact_goal):
            rotation_weight[indices] *= 1 - 0.75 * strength
        for _ in range(3):
            self.kinematics.qpos[self.qpos] = qpos
            mj.mj_kinematics(self.model, self.kinematics)
            mj.mj_comPos(self.model, self.kinematics)
            for i, body in enumerate(self.bodies):
                current = self.kinematics.xmat[body].reshape(3, 3)
                mj.mju_mat2Quat(quaternion, (goals[i] @ current.T).ravel())
                mj.mju_quat2Vel(error[i], quaternion, 1.0)
                mj.mj_jacBody(self.model, self.kinematics, None, self.jacobian, body)
                jacobian[i] = self.jacobian[:, self.qvel]
            jac = (jacobian * rotation_weight[..., None]).reshape(-1, len(self.qvel))
            matrix = jac.T @ jac + self.damping
            rhs = jac.T @ (error * rotation_weight).ravel() + self.damping @ (
                self.stand - qpos
            )
            if palms is not None:
                self.hands.add_tasks(self.kinematics, palms, contacts, matrix, rhs)
            correction = np.linalg.solve(matrix, rhs)
            blocked = ((qpos <= self.lower) & (correction < 0)) | (
                (qpos >= self.upper) & (correction > 0)
            )
            if contacts and blocked.any():
                # A saturated joint cannot contribute to the requested motion.
                free = ~blocked
                correction[blocked] = 0
                correction[free] = np.linalg.solve(
                    matrix[np.ix_(free, free)], rhs[free]
                )
            qpos = (qpos + correction.clip(-0.25, 0.25)).clip(self.lower, self.upper)
        self.goal_position = qpos

    def clear_buffer(self) -> None:
        self.samples.clear()
        self.last_pelvis = None
        self.translation_goal.fill(0)
        self.buffering = True
        self.goal_position = self.position.copy()

    def capture(self, frame: PoseFrame) -> None:
        previous = self.samples[-1] if self.samples else None
        dt = frame.received_at - previous.time if previous is not None else POLICY_DT
        if dt <= 0:
            return
        if dt > FRAME_TIMEOUT:
            self.clear_buffer()
            previous = None
            dt = POLICY_DT
        self.update_goals(frame, dt)
        blend = 1 - np.exp(-dt / POSE_SMOOTHING)
        position = previous.position if previous is not None else self.position
        quaternion = (
            previous.quaternion if previous is not None else self.quaternion
        ).copy()
        contact = previous.contact_blend if previous is not None else self.contact_blend
        translation = previous.translation if previous is not None else np.zeros(3)
        max_step = 0.09 * dt / POLICY_DT
        step = (blend * (self.goal_position - position)).clip(-max_step, max_step)
        angular_step = np.empty(3)
        mj.mju_subQuat(angular_step, self.goal_quaternion, quaternion)
        mj.mju_quatIntegrate(quaternion, angular_step, blend)
        self.samples.append(
            MotionSample(
                frame.received_at,
                position + step,
                quaternion,
                contact + blend * (self.contact_goal - contact),
                translation + blend * (self.translation_goal - translation),
            )
        )

    def reference(
        self, frame: PoseFrame, now: float
    ) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        self.capture(frame)
        requested = now - self.delay
        latest_start = self.samples[-1].time - self.reference_times[-1]
        start = min(requested, latest_start)
        self.buffering = start < self.samples[0].time or requested - start > POLICY_DT
        count = len(self.reference_times)
        if len(self.samples) < 2 or start < self.samples[0].time:
            # Hold the calibrated or paused pose until a full window is available.
            positions = np.broadcast_to(self.position, (count, len(self.position)))
            rotations = np.broadcast_to(rotation_matrix(self.quaternion), (count, 3, 3))
            return positions, np.zeros_like(positions), rotations, np.zeros((count, 3))

        while len(self.samples) > 2 and self.samples[1].time <= start:
            self.samples.popleft()
        times = np.array([sample.time for sample in self.samples])
        query = (start + self.reference_times).clip(times[0], times[-1])
        right = np.searchsorted(times, query, side="right").clip(1, len(times) - 1)
        left = right - 1
        dt = times[right] - times[left]
        fraction = (query - times[left]) / dt
        angles = np.stack([sample.position for sample in self.samples])
        span = angles[right] - angles[left]
        positions = angles[left] + fraction[:, None] * span
        velocities = span / dt[:, None]
        path = np.stack([sample.translation for sample in self.samples])
        translation = path[left] + fraction[:, None] * (path[right] - path[left])

        quaternions = np.stack([sample.quaternion for sample in self.samples])
        rotations = np.empty((count, 3, 3))
        angular_step = np.empty(3)
        for i, (a, b, weight) in enumerate(zip(left, right, fraction)):
            quaternion = quaternions[a].copy()
            mj.mju_subQuat(angular_step, quaternions[b], quaternion)
            mj.mju_quatIntegrate(quaternion, angular_step, weight)
            rotations[i] = rotation_matrix(quaternion)
            if i == 0:
                self.quaternion = quaternion

        # The hand controller uses the same delayed pose as the policy.
        self.position = positions[0]
        before = self.samples[left[0]].contact_blend
        after = self.samples[right[0]].contact_blend
        self.contact_blend = before + fraction[0] * (after - before)
        return positions, velocities, rotations, translation - translation[0]

    def apply_arm_targets(self, data: mj.MjData, kp: NDArray, target: NDArray) -> None:
        if self.hands is None or self.contact_blend.max() < 1e-3:
            return
        arms = self.hands.arm_columns
        weight = np.minimum(1.0, 1.5 * self.contact_blend[self.hands.arm_sides])
        # Track the contact pose locally while the policy still controls balance.
        compensation = data.qfrc_bias[self.qvel[arms]] / kp[arms]
        desired = (self.position[arms] + compensation).clip(
            self.lower[arms], self.upper[arms]
        )
        target[arms] += weight * (desired - target[arms])
