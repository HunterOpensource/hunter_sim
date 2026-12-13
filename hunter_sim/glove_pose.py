"""Retarget calibrated 21-point glove landmarks to EC-DexHand joint angles."""

import mujoco as mj
import numpy as np

# Each chain is ordered from the palm to its distal link, in MediaPipe digit order.
CHAINS = (
    ("thumb_0", "thumb_1", "thumb_2", "thumb_3", "thumb_4"),
    ("finger1_1", "finger_2", "finger_3", "finger_4"),
    ("finger1_2", "finger2_2", "finger2_3", "finger2_4"),
    ("finger1_3", "finger3_2", "finger3_3", "finger3_4"),
    ("finger1_4", "finger4_2", "finger4_3", "finger4_4"),
)


def palm_basis(wrist, index, pinky):
    across = pinky - index
    normal = np.cross(across, (index + pinky) * 0.5 - wrist)
    width, area = np.linalg.norm(across), np.linalg.norm(normal)
    if width < 1e-5 or area < 1e-7:
        return None
    across, normal = across / width, normal / area
    return np.stack((across, np.cross(normal, across), normal))


def glove_directions(hand):
    if (
        not isinstance(hand, dict)
        or hand.get("enabled") is not True
        or hand.get("connected") is not True
    ):
        return None
    try:
        points = np.asarray(hand.get("mediapipe"))
    except (ValueError, OverflowError):
        return None
    if (
        points.shape != (21, 3)
        or points.dtype.kind not in "ifu"
        or not np.isfinite(points).all()
    ):
        return None
    points = points.astype(float)
    if np.abs(points).max() > 10:  # Landmarks in meters relative to the glove root.
        return None
    basis = palm_basis(points[0], points[5], points[17])
    bones = np.diff(points[1:].reshape(5, 4, 3), axis=1).reshape(15, 3)
    lengths = np.linalg.norm(bones, axis=1)
    if basis is None or np.any(lengths < 1e-5):
        return None
    return (bones / lengths[:, None]) @ basis.T


class HandRetargeter:
    def __init__(self, model: mj.MjModel, side: str):
        self.model = model
        self.data = mj.MjData(model)
        prefix = f"{side}_hand_"
        self.names = [prefix + name for chain in CHAINS for name in chain]
        self.joints = np.array([model.joint(name).id for name in self.names])
        self.qpos = model.jnt_qposadr[self.joints]
        self.lower, self.upper = model.jnt_range[self.joints].T
        # The final three joints anchor the three observed phalanges of each digit.
        self.anchors = np.array(
            [[model.joint(prefix + n).id for n in chain[-3:]] for chain in CHAINS]
        )
        self.tips = [model.site(prefix + chain[-1] + "_tip").id for chain in CHAINS]
        mj.mj_kinematics(model, self.data)
        self.basis = palm_basis(
            self.data.body(prefix + "base_link").xpos,
            self.data.xanchor[self.anchors[1, 0]],
            self.data.xanchor[self.anchors[4, 0]],
        )
        # A hinge rotates only its descendant bones. The resulting Jacobian is
        # block diagonal across digits, with one 3-vector per phalanx direction.
        self.ancestors = np.zeros((15, len(self.joints)), dtype=bool)
        offset = 0
        for digit, chain in enumerate(CHAINS):
            for segment in range(3):
                stop = offset + len(chain) - 2 + segment
                self.ancestors[3 * digit + segment, offset:stop] = True
            offset += len(chain)
        self.damping = 0.045 * np.eye(len(self.joints))

    def targets(self, directions):
        desired = directions @ self.basis
        q = self.data.qpos[self.qpos]
        for _ in range(5):
            self.data.qpos[self.qpos] = q
            mj.mj_kinematics(self.model, self.data)
            points = np.concatenate(
                (
                    self.data.xanchor[self.anchors],
                    self.data.site_xpos[self.tips, None, :],
                ),
                axis=1,
            )
            bones = np.diff(points, axis=1).reshape(15, 3)
            bones /= np.linalg.norm(bones, axis=1)[:, None]
            error = (desired - bones).ravel()
            # d(direction)/d(angle) = hinge axis cross direction.
            jac = np.cross(self.data.xaxis[self.joints], bones[:, None, :])
            jac *= self.ancestors[:, :, None]
            jac = jac.transpose(0, 2, 1).reshape(45, len(q))
            delta = np.linalg.solve(jac.T @ jac + self.damping, jac.T @ error)
            update = (q + delta.clip(-0.25, 0.25)).clip(self.lower, self.upper)
            if np.max(np.abs(update - q)) < 1e-4:
                q = update
                break
            q = update
        self.data.qpos[self.qpos] = q
        return dict(zip(self.names, q))
