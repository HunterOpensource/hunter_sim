"""Retarget external 29-DoF qpos recordings into 50 Hz Hunter motion clips."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import mujoco as mj
import numpy as np

from hunter_sim.assets import (
    BODY_LABELS,
    DEFAULT_DEPLOY,
    PROJECT_ROOT,
    DeployAssets,
    load_model,
)
from hunter_sim.policies import AmpPolicy, POLICY_DT


def resample(path):
    if path.suffix == ".csv":
        q = np.loadtxt(path, delimiter=",")
        q[:, 3:7] = q[:, [6, 3, 4, 5]]
        fps = 60.0
    else:
        with np.load(path, allow_pickle=False) as archive:
            q = archive["qpos"].astype(float)
            fps = float(archive["fps"].item())
    if q.ndim != 2 or q.shape[1] != 36 or not np.isfinite(q).all() or fps <= 0:
        raise ValueError(path)
    # Keep both endpoints. Interpolate quaternions on the short arc.
    quat = q[:, 3:7]
    quat[1:] *= np.cumprod(np.where((quat[1:] * quat[:-1]).sum(1) < 0, -1, 1))[:, None]
    frames = round((len(q) - 1) / (fps * POLICY_DT)) + 1
    samples = np.linspace(0, len(q) - 1, frames)
    result = np.stack([np.interp(samples, np.arange(len(q)), v) for v in q.T], axis=1)
    result[:, 3:7] /= np.linalg.norm(result[:, 3:7], axis=1, keepdims=True)
    return result


def axes(model, tasks):
    ids = [model.body(body + "_link").id for body, axis, weight in tasks]
    xyz = np.eye(3)[[axis for body, axis, weight in tasks]]
    return np.array(ids), xyz


def solve(source, target, names, q):
    # Fit link directions in pelvis coordinates, using the actual joint axes and
    # parent chains of each MJCF. Fixed wrists have no pitch/yaw variables.
    tasks = [("torso", 0, 1.0), ("torso", 2, 1.0)]
    for side in ("left_", "right_"):
        wrist = "wrist_yaw" if side + "wrist_yaw_joint" in names else "wrist_roll"
        tasks.extend(
            (side + part, axis, w)
            for part, axis, w in (
                ("hip_yaw", 2, 1.2),
                ("knee", 2, 1.25),
                ("ankle_roll", 0, 1.2),
                ("ankle_roll", 2, 1.5),
                ("shoulder_yaw", 2, 1.0),
                ("elbow", 0, 1.0),
                (wrist, 0, 0.45),
                (wrist, 2, 0.35),
            )
        )
    src_ids, dirs = axes(source, tasks)
    dst_ids, _ = axes(target, tasks)
    src = mj.MjData(source)
    dst = mj.MjData(target)
    src.qpos[:7] = dst.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
    joint = np.array([target.joint(n).id for n in names])
    cols = target.jnt_qposadr[joint]
    low, high = target.jnt_range[joint].T
    prior = q[:, [source.joint(n).qposadr[0] for n in names]]
    w = np.array([t[2] for t in tasks])[:, None]
    mask = np.zeros((len(tasks), len(names), 1))
    for i, body in enumerate(dst_ids):
        while body:
            mask[i, target.jnt_bodyid[joint] == body] = 1
            body = target.body_parentid[body]
    eye = np.eye(len(names))
    results = []
    prev = np.clip(prior[0], low, high)
    for sample, seed in zip(q, prior, strict=True):
        src.qpos[7:] = sample[7:]
        mj.mj_kinematics(source, src)
        goal = (src.xmat[src_ids].reshape(-1, 3, 3) @ dirs[:, :, None])[:, :, 0]
        pose = np.clip(seed, low, high)
        for _ in range(3):
            dst.qpos[cols] = pose
            mj.mj_kinematics(target, dst)
            current = (dst.xmat[dst_ids].reshape(-1, 3, 3) @ dirs[:, :, None])[:, :, 0]
            jac = np.cross(dst.xaxis[joint][None, :, :], current[:, None, :]) * mask
            jac = (jac.transpose(0, 2, 1) * w[:, :, None]).reshape(-1, len(names))
            rhs = (
                jac.T @ ((goal - current) * w).ravel()
                + 0.08 * (seed - pose)
                + 0.04 * (prev - pose)
            )
            step = np.linalg.solve(jac.T @ jac + 0.15 * eye, rhs)
            pose = np.clip(pose + np.clip(step, -0.2, 0.2), low, high)
        results.append(pose)
        prev = pose
    positions = np.asarray(results)
    padded = np.pad(positions, ((2, 2), (0, 0)), mode="edge")
    return sum(k * padded[i : i + len(q)] for i, k in enumerate((1, 4, 6, 4, 1))) / 16


def leg_length(model):
    data = mj.MjData(model)
    mj.mj_kinematics(model, data)
    hip, knee, ankle = (
        data.body("left_" + name + "_link").xpos
        for name in ("hip_pitch", "knee", "ankle_pitch")
    )
    return np.linalg.norm(hip - knee) + np.linalg.norm(knee - ankle)


def motion(model, names, q, position, scale):
    # Scale horizontal travel by leg length. Project the lowest collision
    # surface to the floor after retargeting the joint angles.
    data = mj.MjData(model)
    cols = [model.joint(n).qposadr[0] for n in names]
    floor = model.geom("floor").id
    colliders = np.flatnonzero((model.geom_group == 3) & (model.geom_bodyid != 0))
    quat = q[:, 3:7].copy()
    travel = q[:, :3].copy()
    travel[:, :2] = smooth(travel[:, :2], 1.35) * scale
    travel[:, :2] -= travel[0, :2].copy()
    angular = np.empty_like(travel)
    for i, row in enumerate(position):
        data.qpos[:3] = [0, 0, 2]
        data.qpos[3:7] = quat[i]
        data.qpos[cols] = row
        mj.mj_fwdPosition(model, data)
        gap = min(
            mj.mj_geomDistance(model, data, floor, g, 5.0, None) for g in colliders
        )
        travel[i, 2] = 2.001 - gap
        a, b = max(0, i - 1), min(len(q) - 1, i + 1)
        mj.mju_subQuat(angular[i], quat[b], quat[a])
        mat = np.empty(9)
        mj.mju_quat2Mat(mat, quat[a])
        angular[i] = mat.reshape(3, 3) @ angular[i] / ((b - a) * POLICY_DT)
    return dict(
        fps=np.array([50]),
        joint_names=np.array(names),
        joint_pos=position.astype("f4"),
        joint_vel=np.gradient(position, POLICY_DT, axis=0).astype("f4"),
        root_pos_w=travel.astype("f4"),
        root_quat_w=quat.astype("f4"),
        root_lin_vel_w=np.gradient(travel, POLICY_DT, axis=0).astype("f4"),
        root_ang_vel_w=angular.astype("f4"),
    )


def smooth(values, sigma):
    radius = int(np.ceil(3 * sigma))
    weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
    return sum(
        w * padded[i : i + len(values)] for i, w in enumerate(weights / weights.sum())
    )


def optimize(positions, quat, stand, strength):
    # Symmetric filtering leaves the beat unchanged. Reduce the range of the
    # supporting joints more than the arms for challenging low stances.
    scale = np.full(len(stand), strength * 0.25)
    scale[:12] = strength
    scale[12:15] = strength * 0.55
    pos = smooth(positions, 1.35)
    pos = pos + (stand - pos) * scale
    rotation = smooth(quat, 1.35)
    rotation /= np.linalg.norm(rotation, axis=1, keepdims=True)
    return pos.astype("f4"), rotation.astype("f4")


def ease_tilt(rot, weight, tilt_blend):
    # Reduce pelvis tilt about the horizontal axes while keeping the
    # vertical twist and quaternion sign continuous.
    mask = weight[:, 0] > 0
    local = rot[mask].astype(float)
    local[:, 1:3] *= 1 - tilt_blend * weight[mask]
    rot[mask] = local / np.linalg.norm(local, axis=1, keepdims=True)


def ease_long_taichi(pos, rot, stand, reach_blend, tilt_blend):
    # A deep squat can bring the Hunter pelvis below the reset height.
    # Ease two-leg crouches toward a supported stance.
    depth = np.min(pos[:, [3, 9]], axis=1)
    effort = np.clip((depth - 1.42) / 0.85, 0, 1)
    envelope = np.max(
        np.lib.stride_tricks.sliding_window_view(np.pad(effort, 12), 25), axis=-1
    )
    blend = smooth(envelope[:, None], 7)
    pos[:, :12] += 0.36 * blend * (stand[:12] - pos[:, :12])
    # The extended single-leg stance in scene 1307 can destabilize the
    # supporting foot. Ease into and out of a smaller reach over two seconds.
    weight = np.clip((5 - np.abs(np.arange(len(pos)) / 50 - 191.5)) / 2, 0, 1)[:, None]
    weight = weight**2 * (3 - 2 * weight)
    count = 15 if tilt_blend else 12
    pos[:, :count] += reach_blend * weight * (stand[:count] - pos[:, :count])
    if tilt_blend:
        ease_tilt(rot, weight, tilt_blend)
    return pos, rot


LIBRARY = PROJECT_ROOT / "assets/dances"


def acceleration_p99(pos):
    return float(np.percentile(np.abs(np.diff(pos, n=2, axis=0)) / POLICY_DT**2, 99))


def convert(robot, entries, source_dir, source_xml):
    assets = DeployAssets(DEFAULT_DEPLOY, robot)
    amp = AmpPolicy(assets)
    names = amp.names
    model = load_model(assets, names)
    source = mj.MjModel.from_xml_path(str(source_xml))
    expected = json.loads((source_dir / "source/AIST_joint_names.json").read_text())[
        "joint_names"
    ]
    if [source.joint(i).name for i in range(1, source.njnt)] != expected:
        raise ValueError("Source model joint order mismatch")
    scale = leg_length(model) / leg_length(source)
    limits = model.jnt_range[[model.joint(n).id for n in names]]
    for base in (source_dir, LIBRARY):
        (base / robot).mkdir(exist_ok=True, parents=True)
    results = {}
    for entry in entries:
        key = entry["key"]
        path = source_dir / "source" / entry["source"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(path)
        q = resample(path)
        raw = solve(source, model, names, q).astype("f4")
        pos, rot = optimize(
            raw.astype(float),
            q[:, 3:7].astype("f4").astype(float),
            amp.stand,
            entry.get("stance_by_robot", {}).get(robot, entry["stance_blend"]),
        )
        if key == "breaking":
            # Ease the fast step before the final bow without changing the arms.
            strength = entry["footwork_blend"].get(robot, 0.0)
            if strength:
                phase = np.clip(
                    (3 - np.abs(np.arange(len(pos)) / 50 - 24.5)) / 1.2, 0, 1
                )[:, None]
                pos[:, :12] += (
                    strength
                    * (phase**2 * (3 - 2 * phase))
                    * (amp.stand[:12] - pos[:, :12])
                )
            # The final bow starts at 28 seconds.
            weight = np.clip((np.arange(len(pos)) / 50 - 28) / 0.9, 0, 1)[:, None]
            ease_tilt(rot, weight**2 * (3 - 2 * weight), entry["end_tilt_blend"])
        if key == "taichi_long":
            pos, rot = ease_long_taichi(
                pos, rot, amp.stand, **entry["single_leg"][robot]
            )
        if np.any(pos < limits[:, 0] - 1e-6) or np.any(pos > limits[:, 1] + 1e-6):
            raise ValueError(f"{robot} {key}: out of range")
        q[:, 3:7] = rot
        arrays = motion(model, names, q, pos, scale)
        if not all(
            np.isfinite(v).all() for k, v in arrays.items() if k != "joint_names"
        ):
            raise ValueError(key)
        results[key] = dict(
            frames=len(pos),
            joint_change_rms_deg=float(np.rad2deg(np.sqrt(np.mean((pos - raw) ** 2)))),
            ik_acc_p99=acceleration_p99(raw),
            final_acc_p99=acceleration_p99(pos),
            max_joint_speed_rad_s=float(np.max(np.abs(arrays["joint_vel"]))),
            root_z_range_m=[
                float(f(arrays["root_pos_w"][:, 2])) for f in (np.min, np.max)
            ],
        )
        np.savez_compressed(source_dir / robot / (key + ".npz"), **arrays)
        np.savez_compressed(
            LIBRARY / robot / (key + ".npz"),
            joint_names=names,
            position=pos,
            rotation=rot,
            translation=arrays["root_pos_w"],
        )
        print(robot, key, len(q), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir", type=Path, required=True,
        help="Directory containing manifest.json and source/",
    )
    parser.add_argument(
        "--source-xml", type=Path, required=True, help="Source robot MJCF"
    )
    args = parser.parse_args()
    source_dir = args.source_dir
    entries = json.loads((source_dir / "manifest.json").read_text())
    for entry in entries:
        # Older manifests include the source robot code in the motion name.
        entry["key"] = re.sub(r"^[A-Za-z]\d+_", "", entry["key"])
    keys = {entry["key"] for entry in entries}
    if len(keys) != len(entries):
        raise ValueError("Duplicate motion names in manifest")
    library = [
        {k: e[k] for k in ("key", "title", "source_frames", "source_fps")}
        for e in entries
    ]
    # Preserve independent clips when regenerating the library.
    catalog = LIBRARY / "library.json"
    if catalog.is_file():
        library.extend(
            item for item in json.loads(catalog.read_text()) if item["key"] not in keys
        )
    # Only keep one pair of source and target meshes in memory at a time.
    results = {
        robot: convert(robot, entries, source_dir, args.source_xml)
        for robot in BODY_LABELS
    }
    (source_dir / "quality.json").write_text(json.dumps(results, indent=2) + "\n")
    (LIBRARY / "library.json").write_text(
        json.dumps(library, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
