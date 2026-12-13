"""Import the supported original LAFAN1 BVH recordings into the local motion library."""

import argparse
import hashlib
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from hunter_sim.assets import (
    BODY_LABELS,
    DEFAULT_DEPLOY,
    PROJECT_ROOT,
    DeployAssets,
    load_model,
)
from hunter_sim.dances import Dance
from hunter_sim.policies import AmpPolicy
from tools.import_dances import axes, retarget, unit

LAFAN_WALK = Dance("lafan_walk", "LAFAN1 · 直线步行", 271, 30, compare=True)
LAFAN_DANCE = Dance("lafan_dance", "LAFAN1 · 自由舞", 634, 30, compare=True)

# Identify original takes by their LF-normalized content, including renamed downloads.
TAKES = {
    "2d2517b2b7c2f50c5392b64815c35547c92ee165429610ea0ee7cedec07eb228": (
        LAFAN_WALK,
        60,
    ),
    "f3223a0581cb7bafcae6bc3bbe4793579e53d3b96eaff4bb7874f51eb9a83130": (
        LAFAN_DANCE,
        287,
    ),
}


def bvh_pose(raw, clip, first_frame):
    hierarchy, motion = raw.split("MOTION")
    rows = np.loadtxt(
        StringIO(motion.strip()), skiprows=2, max_rows=first_frame + clip.source_frames
    )
    # Calibrate the sole and hand axes on a planted stance before the chosen phrase.
    neutral = 0 if clip == LAFAN_DANCE else first_frame
    rows = np.concatenate([rows[neutral : neutral + 1], rows[first_frame:]])
    time = np.arange(clip.source_frames) / clip.source_fps
    # Source world is Y-up. Hunter axes are forward, left, up.
    basis = np.eye(3)[[2, 0, 1]]
    points, rotations = {}, {}
    stack = []
    channel = 0
    for line in hierarchy.splitlines():
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0] in ("ROOT", "JOINT", "End"):
            stack.append(tokens[1])
        elif tokens[0] == "}":
            stack.pop()
        elif tokens[0] == "OFFSET":
            offset = np.array(tokens[1:], dtype=float) * 0.01
        elif tokens[0] == "CHANNELS":
            name = stack[-1]
            if len(stack) == 1:
                points[name] = rows[:, :3] @ basis.T * 0.01
                parent_rotation = basis
                channel += 3
            else:
                parent_rotation = rotations[stack[-2]]
                points[name] = points[stack[-2]] + parent_rotation @ offset
            order = "".join(label[0] for label in tokens[-3:])
            local = Rotation.from_euler(
                order, rows[:, channel : channel + 3], degrees=True
            )
            rotations[name] = parent_rotation @ local.as_matrix()
            channel += 3

    # On this BVH skeleton hips +X points up, +Z points to anatomical left.
    root = rotations["Hips"][:, :, [1, 2, 0]]
    left = points["LeftArm"] - points["RightArm"]
    up = points["Neck"] - points["Spine2"]
    torso = axes(np.cross(left, up), left)
    targets = [torso[:, :, 0], torso[:, :, 2]]
    sole_heights = []
    for side in ("Left", "Right"):
        hip, knee, ankle, toe, shoulder, elbow, wrist = (
            points[side + name]
            for name in ("UpLeg", "Leg", "Foot", "Toe", "Arm", "ForeArm", "Hand")
        )
        # The ankle-to-toe ray slopes down even with a flat sole. Use the planted
        # first frame to identify the sole axes in the BVH foot's local frame.
        rotation = rotations[side + "Foot"]
        forward = (toe - ankle)[0].copy()
        forward[2] = 0
        flat = axes(forward, np.cross([0, 0, 1], forward))
        sole = rotation @ rotation[0].T @ flat
        if clip == LAFAN_DANCE:
            # Heel and toe support points are on the floor in the opening stance.
            toe_length = np.linalg.norm(forward)
            for x in (-toe_length / 3, toe_length):
                contact = ankle + sole @ np.array([x, 0.0, -ankle[0, 2]])
                sole_heights.append(contact[:, 2])
        hand_rotation = rotations[side + "Hand"]
        hand_axis = hand_rotation[0].T @ unit((wrist - elbow)[0])
        targets.extend(
            [
                knee - hip,
                ankle - knee,
                sole[:, :, 0],
                sole[:, :, 2],
                elbow - shoulder,
                wrist - elbow,
                hand_rotation @ hand_axis,
            ]
        )
    return (
        time,
        points["Hips"][1:],
        root[1:],
        unit(np.stack(targets, axis=1)[1:]),
        np.maximum(0, np.min(sole_heights, axis=0)[1:])
        if sole_heights
        else np.zeros(len(time)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bvh", type=Path)
    args = parser.parse_args()
    raw = args.bvh.read_text(encoding="ascii")
    take = TAKES.get(hashlib.sha256(raw.encode("ascii")).hexdigest())
    if take is None:
        parser.error("需要 LAFAN1 原始 walk1_subject1.bvh 或 dance1_subject1.bvh")
    motion, first_frame = take
    source = bvh_pose(raw, motion, first_frame)
    with TemporaryDirectory(dir=PROJECT_ROOT / "assets/dances") as tmp:
        for robot in BODY_LABELS:
            assets = DeployAssets(DEFAULT_DEPLOY, robot)
            amp = AmpPolicy(assets)
            model = load_model(assets, amp.names)
            clip = retarget(model, amp.names, amp.stand, source)
            np.savez_compressed(Path(tmp) / f"{robot}.npz", **clip)
            del model
        for robot in BODY_LABELS:
            output = motion.path(robot)
            output.parent.mkdir(exist_ok=True, parents=True)
            (Path(tmp) / f"{robot}.npz").replace(output)


if __name__ == "__main__":
    main()
