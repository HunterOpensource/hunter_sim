"""Bundled dances, martial arts and skills with model-specific 50 Hz trajectories."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .assets import PROJECT_ROOT
from .policies import (
    POLICY_DT,
    StandTransition,
    rotation_matrix,
    stand_transition,
    yaw_quaternion,
)

if TYPE_CHECKING:
    from .simulation import Simulation


@dataclass(frozen=True)
class Dance:
    key: str
    title: str
    source_frames: int
    source_fps: int
    replay: bool = False
    compare: bool = False
    returns_to_idle: bool = False

    def path(self, robot: str) -> Path:
        return PROJECT_ROOT / "assets/dances" / robot / f"{self.key}.npz"

    @property
    def duration(self) -> float:
        return (self.source_frames - 1) / self.source_fps

    @property
    def frames(self) -> int:
        return round(self.duration / POLICY_DT) + 1


DANCES = tuple(
    Dance(**entry, compare=True)
    for entry in json.loads((PROJECT_ROOT / "assets/dances/library.json").read_text())
)


def available_dances(body_robot: str) -> list[Dance]:
    return [clip for clip in DANCES if clip.path(body_robot).is_file()]


@dataclass
class DancePlayback:
    dance: Dance
    motion: StandTransition
    translation: NDArray | None
    intro_frames: int
    reference_height: NDArray | None = None

    def matches_pose(self, height: float, rotation: NDArray) -> bool:
        """Recognize intentional low stances and inversion only near their references."""
        frame = self.motion.index - 1 - self.intro_frames
        if self.reference_height is None or not 0 <= frame < self.dance.frames:
            return False
        # Allow 40 ms of tracking lag or lead during fast rotations. Comparing
        # gravity in body coordinates makes the test independent of yaw.
        start = max(0, frame - 2)
        stop = min(self.dance.frames, frame + 3)
        up = self.motion.rotation[
            self.intro_frames + start : self.intro_frames + stop, 2
        ]
        levels = self.reference_height[start:stop]
        return bool(
            np.any(
                (height >= np.maximum(0.12, levels - 0.10))
                & (up @ rotation[2] >= np.cos(np.deg2rad(30)))
                & ((height >= 0.36) | (levels <= 0.46))
                & ((rotation[2, 2] >= 0.43) | (up[:, 2] <= 0.58))
            )
        )

    @property
    def elapsed(self) -> float:
        return float(
            np.clip(
                (self.motion.index - self.intro_frames) * POLICY_DT,
                0,
                self.dance.duration,
            )
        )

    @classmethod
    def load(cls, dance: Dance, sim: "Simulation") -> "DancePlayback":
        robot, names = sim.assets.body_robot, sim.joint_names
        root, rotation = sim.root, sim.rotation
        path = dance.path(robot)
        count = dance.frames
        with np.load(path, allow_pickle=False) as archive:
            positions = archive["position"]
            quaternions = archive["rotation"]
            path_xyz = archive["translation"] if "translation" in archive else None
            travel = path_xyz if dance.replay else None
            if (
                tuple(archive["joint_names"]) != names
                or (dance.replay and travel is None)
                or positions.shape != (count, len(names))
                or quaternions.shape != (count, 4)
                or not np.isfinite(positions).all()
                or not np.allclose(np.linalg.norm(quaternions, axis=1), 1, atol=1e-4)
                or (
                    path_xyz is not None
                    and (
                        path_xyz.shape != (count, 3) or not np.isfinite(path_xyz).all()
                    )
                )
            ):
                raise ValueError(f"{dance.title} 的轨迹与当前机器人不匹配")
        rotations = np.stack([rotation_matrix(q) for q in quaternions])
        alignment = (
            rotation_matrix(yaw_quaternion(rotation))
            @ rotation_matrix(yaw_quaternion(rotations[0])).T
        )
        rotations = alignment @ rotations
        intro = stand_transition(
            sim.data.qpos[sim.qpos], rotation, positions[0], rotations[0], 1.0
        )
        chunks = [
            intro,
            StandTransition(
                positions, np.gradient(positions, POLICY_DT, axis=0), rotations
            ),
        ]
        if travel is not None:
            travel = travel @ alignment.T
            travel[:, :2] += root[:2] - travel[0, :2]
            weight = np.arange(len(intro.position))[:, None] / len(intro.position)
            weight = weight**2 * (3 - 2 * weight)
            paths = [root[:3] + weight * (travel[0] - root[:3]), travel]
            if not dance.returns_to_idle:
                outro = stand_transition(
                    positions[-1],
                    rotations[-1],
                    sim.stand,
                    rotation_matrix(yaw_quaternion(rotations[-1])),
                    1.0,
                )
                chunks.append(outro)
                final = np.array((*travel[-1, :2], sim.stand_height))
                paths.append(travel[-1] + weight * (final - travel[-1]))
            travel = np.concatenate(paths)
        motion = StandTransition(
            np.concatenate([c.position for c in chunks]),
            np.concatenate([c.velocity for c in chunks]),
            np.concatenate([c.rotation for c in chunks]),
        )
        heights = path_xyz[:, 2].copy() if path_xyz is not None else None
        return cls(dance, motion, travel, len(intro.position), heights)
