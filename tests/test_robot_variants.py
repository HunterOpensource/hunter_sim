import hashlib
import unittest
from unittest.mock import Mock, patch

import numpy as np

from hunter_sim.assets import DEFAULT_DEPLOY, DeployAssets
from hunter_sim.policies import AmpPolicy, MimicPolicy
from hunter_sim.rebocap import BONES, PoseFrame
from hunter_sim.simulation import Simulation


class RobotVariantTests(unittest.TestCase):
    def test_incompatible_mimic_reference_windows(self):
        assets = DeployAssets(DEFAULT_DEPLOY)
        names = AmpPolicy(assets).names
        metadata = MimicPolicy(assets, names).metadata
        for key, value in (
            ("reference_stride", "5"),
            ("goal_frame_stride", "5"),
            ("goal_frame_offsets", "0,2,4,6,8,10,12,14,16,19"),
            ("reference_frames", "2"),
        ):
            with (
                self.subTest(key=key),
                patch("hunter_sim.policies.cpu_session") as load,
            ):
                session = load.return_value
                session.get_modelmeta.return_value.custom_metadata_map = {
                    **metadata,
                    key: value,
                }
                with self.assertRaisesRegex(ValueError, "s2"):
                    MimicPolicy(assets, names)

    def test_action_limits_and_history(self):
        for robot, limit in (
            ("hunter130s", None),
            ("hunter130s", 10.0),  # Also exercise optional clipping on older exports.
            ("hunter130", None),
        ):
            with self.subTest(robot=robot):
                policy = AmpPolicy(DeployAssets(DEFAULT_DEPLOY, robot))
                self.assertIsNone(policy.clip_actions)
                policy.clip_actions = limit
                n = len(policy.names)
                raw = np.linspace(-12, 12, n, dtype=np.float32)
                expected = np.clip(raw, -limit, limit) if limit else raw.copy()
                policy.session = Mock()
                policy.session.run.return_value = (raw[None, :],)
                obs = (policy.stand, np.zeros(n), np.zeros(3), np.zeros(3), np.zeros(3))
                np.testing.assert_allclose(
                    policy.target(*obs), policy.stand + policy.scale * expected
                )
                policy.target(*obs)
                np.testing.assert_array_equal(policy.history[-1, -n:], expected)
                policy.reset()
                policy.target(*obs)
                np.testing.assert_array_equal(policy.history[:, -n:], 0)

    def test_bundled_robots(self):
        for robot, count, amp_task, amp_step, mimic_sha256 in (
            (
                "hunter130s",
                29,
                "Hunter130S-AMP-Flat",
                20800,
                "98d9366d8b90c41fc285f10146622907296326218e95741ae5ffe0abb566bd2e",
            ),
            (
                "hunter130",
                25,
                "Hunter130-AMP-Flat",
                23700,
                "81efd0f3fd8720858f9458eab193a3cb053cbd706e931a1a51a5fbeaf0f5e02d",
            ),
        ):
            with self.subTest(robot=robot):
                self.check_simulation(
                    DeployAssets(DEFAULT_DEPLOY, robot),
                    count,
                    amp_task,
                    amp_step,
                    mimic_sha256,
                )

    def check_simulation(self, assets, count, amp_task, amp_step, mimic_sha256):
        sim = Simulation(assets)
        self.assertEqual(sim.model.nu, count)
        self.assertEqual(sim.amp.names, sim.mimic.names)
        self.assertEqual(
            sim.amp.names, tuple(sim.model.actuator(i).name for i in sim.actuators)
        )
        self.assertEqual(sim.amp.history.shape, (4, 9 + 3 * count))
        self.assertEqual(sim.amp.metadata["robot"], assets.body_robot)
        self.assertEqual(
            sim.amp.metadata["run_path"], f"{amp_task}/model_{amp_step}.pt"
        )
        self.assertEqual(sim.mimic.metadata["robot"], assets.robot)
        self.assertEqual(sim.mimic.metadata["checkpoint_step"], "450000")
        self.assertRegex(sim.amp.metadata["source_sha256"], r"^[0-9a-f]{64}$")
        with assets.policy("mimic").open("rb") as model:
            self.assertEqual(
                hashlib.file_digest(model, "sha256").hexdigest(), mimic_sha256
            )
        np.testing.assert_array_equal(sim.mimic.offsets, np.arange(0, 20, 2))

        for direction, limit in ((1, [2, 1, 3]), (-1, [-1, -1, -3])):
            for _ in range(40):
                sim.step(np.full(3, 10.0 * direction))
            np.testing.assert_allclose(sim.command, limit)
            np.testing.assert_allclose(sim.amp.history[-1, 6:9], limit)
            sim.reset()

        forward = np.array((0.8, 0.0, 0.0))
        for _ in range(150):
            sim.step(forward)
        self.assertGreater(sim.root[0], 1.0)
        self.assertEqual(sim.recoveries, 0)
        sim.reset()
        command = np.zeros(3)
        sim.step(command)
        neutral = PoseFrame(dict.fromkeys(BONES, (1, 0, 0, 0)), 0.0)
        sim.start_mocap(neutral)
        np.testing.assert_allclose(sim.mocap.reference_times, np.arange(10) * 0.04)
        for _ in range(50):
            frame = PoseFrame(neutral.rotations, sim.data.time)
            sim.mocap.capture(frame)
            sim.step(command, frame, now=frame.received_at)
        self.assertFalse(sim.mocap.buffering)
        sim.stop_mocap()
        self.assertEqual(sim.mocap_return.position.shape[1], count)
        for _ in range(len(sim.mocap_return.position)):
            sim.step(command)
        self.assertIsNone(sim.mocap_return)
        self.assertEqual(sim.recoveries, 0)
        self.assertTrue(np.isfinite(sim.data.ctrl).all())
