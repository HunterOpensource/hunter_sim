"""Retarget the full CMU ASF/AMC and ACCAD marker takes."""

import argparse
import tempfile
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

from hunter_sim.assets import (
    BODY_LABELS,
    DEFAULT_DEPLOY,
    PROJECT_ROOT,
    DeployAssets,
    load_model,
)
from hunter_sim.dances import Dance
from hunter_sim.policies import POLICY_DT, AmpPolicy

DANCES = (
    Dance("salsa", "萨尔萨", 2140, 60),
    Dance("indian", "印度舞", 4809, 120),
    Dance("modern", "现代舞 · 地面组合", 6424, 120, replay=True),
)

FORWARD, LEFT, UP = np.eye(3)
# CMU world coordinates are left, up, forward. Hunter uses forward, left, up.
CMU_TO_ROBOT = np.eye(3)[[2, 0, 1]]


def unit(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-9)


def axes(forward, left):
    x = unit(forward)
    z = unit(np.cross(x, left))
    return np.stack((x, np.cross(z, x), z), axis=-1)


def cmu_pose(directory, take, fps):
    subject = take.split("_")[0]
    asf = (directory / f"{subject}.asf").read_text()
    bones = {}
    for block in asf.split(":bonedata")[1].split(":hierarchy")[0].split("begin")[1:]:
        fields = {v[0]: v[1:] for line in block.splitlines() if (v := line.split())}
        bones[fields["name"][0]] = fields
    keys = {*bones, "root"}
    channels = {}
    for line in (directory / f"{take}.amc").read_text().splitlines():
        terms = line.split()
        if terms and terms[0] in keys:
            channels.setdefault(terms[0], []).append([float(x) for x in terms[1:]])
    root = np.asarray(channels["root"])
    world = {"root": Rotation.from_euler("xyz", root[:, 3:], degrees=True).as_matrix()}
    for line in asf.split(":hierarchy")[1].splitlines():
        row = line.split()
        if len(row) < 2:
            continue
        parent, *children = row
        for name in children:
            fields = bones[name]
            rot = world[parent]
            if name in channels:
                basis = Rotation.from_euler(
                    "xyz", np.array(fields["axis"][:3], float), degrees=True
                ).as_matrix()
                angles = np.zeros((len(root), 3))
                indices = ["xyz".index(axis[1]) for axis in fields["dof"]]
                angles[:, indices] = channels[name]
                motion = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
                rot = rot @ basis @ motion @ basis.T
            world[name] = rot

    def direction(name):
        return (
            world[name] @ np.array(bones[name]["direction"], float)
        ) @ CMU_TO_ROBOT.T

    def orientation(name):
        return CMU_TO_ROBOT @ world[name] @ CMU_TO_ROBOT.T

    torso = orientation("thorax")
    targets = [torso @ FORWARD, torso @ UP]
    for side in "lr":
        foot = orientation(side + "foot")
        targets.extend(
            [
                direction(side + "femur"),
                direction(side + "tibia"),
                foot @ FORWARD,
                foot @ UP,
                direction(side + "humerus"),
                direction(side + "radius"),
                direction(side + "hand"),
            ]
        )
    # CMU scale: one Acclaim length unit is 1/0.45 inches.
    xyz = root[:, :3] @ CMU_TO_ROBOT.T * (0.0254 / 0.45)
    return (
        np.arange(len(root)) / fps,
        xyz,
        orientation("root"),
        np.stack(targets, axis=1),
        None,
    )


def accad_pose(path):
    with path.open() as stream:
        names = [col.split(":")[1] for col in stream.readline().split()[2::3]]
        data = np.loadtxt(stream)
    time = data[:, 1]
    coords = data[:, 2:].reshape(len(time), -1, 3) * 0.001

    def marker(name):
        points = coords[:, names.index(name)]
        valid = (points > -9).all(axis=1)
        return np.stack(
            [np.interp(time, time[valid], v[valid]) for v in points.T], axis=1
        )

    front = (marker("LFWT") + marker("RFWT")) / 2
    back = (marker("LBWT") + marker("RBWT")) / 2
    left = (marker("LFWT") + marker("LBWT")) / 2
    right = (marker("RFWT") + marker("RBWT")) / 2
    root = axes(front - back, left - right)
    across = marker("LSHO") - marker("RSHO")
    torso_up = (marker("LSHO") + marker("RSHO") - front - back) / 2
    torso = axes(np.cross(across, torso_up), across)
    targets = [torso @ FORWARD, torso @ UP]
    for side, hip, sign in (("L", left, 1), ("R", right, -1)):
        knee, ankle, heel, toe, outer = (
            marker(side + k) for k in ("KNE", "ANK", "HEE", "TOE", "MT5")
        )
        shoulder, elbow, finger, forearm = (
            marker(side + k) for k in ("SHO", "ELB", "FIN", "FRM")
        )
        wrist = (finger + forearm) / 2
        foot = axes(toe - heel, sign * (outer - toe))
        targets.extend(
            [
                knee - hip,
                ankle - knee,
                foot @ FORWARD,
                foot @ UP,
                elbow - shoulder,
                wrist - elbow,
                finger - wrist,
            ]
        )
    # Marker centres have a small clearance even when the dancer touches the floor.
    z = coords[:, :, 2].copy()
    z[z < -9] = np.inf
    lowest = z.min(axis=1)
    clearance = np.maximum(0, lowest - np.percentile(lowest, 10))
    return time, (front + back) / 2, root, unit(np.stack(targets, axis=1)), clearance


def retarget(model, names, stand, source):
    time, xyz, root, world_targets, clearance = source
    times = np.linspace(time[0], time[-1], round((time[-1] - time[0]) / POLICY_DT) + 1)
    pelvis = Slerp(time, Rotation.from_matrix(root))(times)
    local = np.einsum("nji,ntj->nti", root, world_targets)
    target = np.stack(
        [np.interp(times, time, col) for col in local.reshape(len(time), -1).T], axis=-1
    )
    target = unit(
        gaussian_filter1d(
            target.reshape(len(times), -1, 3), 0.65, axis=0, mode="nearest"
        )
    )
    joints = np.array([model.joint(n).id for n in names])
    cols = model.jnt_qposadr[joints]
    lower, upper = model.jnt_range[joints].T
    tasks = [("torso_link", FORWARD, 1.0), ("torso_link", UP, 1.0)]
    for side in ("left", "right"):
        wrist = "wrist_yaw" if side + "_wrist_yaw_joint" in names else "wrist_roll"
        tasks.extend(
            (side + "_" + link + "_link", axis, weight)
            for link, axis, weight in (
                ("hip_yaw", -UP, 1.3),
                ("knee", -UP, 1.25),
                ("ankle_roll", FORWARD, 0.75),
                ("ankle_roll", UP, 1.0),
                ("shoulder_yaw", -UP, 1.0),
                ("elbow", FORWARD, 1.0),
                (wrist, FORWARD, 0.45),
            )
        )
    bodies = [model.body(name).id for name, _, _ in tasks]
    directions = np.stack([vec for _, vec, _ in tasks])
    weights = np.array([weight for _, _, weight in tasks])[:, None]
    chain = np.zeros((len(tasks), len(joints)))
    for i, body in enumerate(bodies):
        while body:
            chain[i, model.jnt_bodyid[joints] == body] = 1
            body = model.body_parentid[body]
    data = mj.MjData(model)
    pose = stand.copy()
    poses = []
    for i, goal in enumerate(target):
        previous = pose.copy()
        for _ in range(20 if i == 0 else 3):
            data.qpos[cols] = pose
            mj.mj_kinematics(model, data)
            vectors = (data.xmat[bodies].reshape(-1, 3, 3) @ directions[:, :, None])[
                :, :, 0
            ]
            jac = (
                np.cross(data.xaxis[joints][None, :, :], vectors[:, None, :])
                * chain[:, :, None]
            )
            jac = (jac.transpose(0, 2, 1) * weights[:, :, None]).reshape(
                -1, len(joints)
            )
            rhs = (
                jac.T @ ((goal - vectors) * weights).ravel()
                + 0.003 * (stand - pose)
                + 0.025 * (previous - pose)
            )
            step = np.linalg.solve(jac.T @ jac + 0.047 * np.eye(len(joints)), rhs)
            pose = np.clip(pose + step.clip(-0.24, 0.24), lower, upper)
        poses.append(pose)
    position = np.asarray(poses)
    quat = pelvis.as_quat()[:, [3, 0, 1, 2]]
    clip = {
        "joint_names": names,
        "position": position.astype("f4"),
        "rotation": quat.astype("f4"),
    }
    if clearance is not None:
        floor = model.geom("floor").id
        colliders = np.flatnonzero(model.geom_group == 3)
        base = model.joint("floating_base_joint").qposadr[0]
        data.qpos[base : base + 7] = (0, 0, 2, 1, 0, 0, 0)

        def ground_height():
            mj.mj_kinematics(model, data)
            gap = min(
                mj.mj_geomDistance(model, data, floor, g, 5.0, None) for g in colliders
            )
            return 2.0 - gap

        data.qpos[cols] = stand
        scale = ground_height() / np.percentile(xyz[:, 2], 85)
        travel = (xyz - xyz[0]) * scale
        path = np.stack([np.interp(times, time, col) for col in travel.T], axis=1)
        airborne = np.interp(times, time, clearance) * scale
        for i, q in enumerate(position):
            data.qpos[cols] = q
            data.qpos[base + 3 : base + 7] = quat[i]
            path[i, 2] = ground_height() + airborne[i] + 0.001
        clip["translation"] = path.astype("f4")
    return clip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    motions = {
        "salsa": cmu_pose(args.source, "60_15", 60),
        "indian": cmu_pose(args.source, "94_11", 120),
        "modern": accad_pose(args.source / "KareenBalsam03.txt"),
    }
    for dance in DANCES:
        if len(motions[dance.key][0]) != dance.source_frames:
            raise ValueError(
                f"{dance.title} source frame count does not match the full take"
            )
    dest = PROJECT_ROOT / "assets/dances"
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)
        for robot in BODY_LABELS:
            assets = DeployAssets(DEFAULT_DEPLOY, robot)
            amp = AmpPolicy(assets)
            model = load_model(assets, amp.names)
            folder = stage / robot
            folder.mkdir()
            for key, source in motions.items():
                clip = retarget(model, amp.names, amp.stand, source)
                np.savez_compressed(folder / f"{key}.npz", **clip)
                print(robot, key, len(clip["position"]), flush=True)
            del model
        for path in stage.glob("*/*.npz"):
            target = dest / path.relative_to(stage)
            target.parent.mkdir(parents=True, exist_ok=True)
            path.replace(target)


if __name__ == "__main__":
    main()
