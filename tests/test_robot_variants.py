import unittest
from unittest.mock import Mock

import numpy as np

from hunter_sim.assets import DEFAULT_DEPLOY, DeployAssets
from hunter_sim.policies import AmpPolicy
from hunter_sim.rebocap import BONES, PoseFrame
from hunter_sim.simulation import Simulation


class RobotVariantTests(unittest.TestCase):
    def test_action_limits_and_history(self):
        for robot, limit in (
            ("hunter130s", None),
            ("hunter130s", 10.0),  # Also exercise optional clipping on older exports.
            ("hunter130_25dof", None),
            ("hunter130_29dof", None),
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
        for robot, count, amp_task, amp_step, mimic_step in (
            ("hunter130s", 29, "Hunter130S-AMP-Flat", 20800, 280540),
            ("hunter130_25dof", 25, "Hunter130-25DoF-AMP-Flat", 23700, 307648),
            ("hunter130_29dof", 29, "Hunter130-29DoF-AMP-Flat", 22200, 289230),
        ):
            with self.subTest(robot=robot):
                self.check_simulation(
                    DeployAssets(DEFAULT_DEPLOY, robot),
                    count,
                    amp_task,
                    amp_step,
                    mimic_step,
                )

    def check_simulation(self, assets, count, amp_task, amp_step, mimic_step):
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
        self.assertEqual(int(sim.mimic.metadata["checkpoint_step"]), mimic_step)
        for policy in (sim.amp, sim.mimic):
            self.assertRegex(policy.metadata["source_sha256"], r"^[0-9a-f]{64}$")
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
