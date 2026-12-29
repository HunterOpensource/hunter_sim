import hashlib
import unittest
from unittest.mock import Mock, patch

import numpy as np

from hunter_sim.assets import DEFAULT_DEPLOY, ROBOT_LABELS, DeployAssets
from hunter_sim.policies import AmpPolicy, MimicPolicy
from hunter_sim.rebocap import BONES, PoseFrame
from hunter_sim.simulation import Simulation


class Hunter130Tests(unittest.TestCase):
    def test_only_hunter130_is_available(self):
        self.assertEqual(ROBOT_LABELS, {"hunter130": "Hunter130"})
        with self.assertRaises(ValueError):
            DeployAssets(DEFAULT_DEPLOY, "unknown")

    def test_incompatible_mimic_reference_windows(self):
        assets = DeployAssets(DEFAULT_DEPLOY)
        names = AmpPolicy(assets).names
        for live, stride, wrong in ((False, 5, 2), (True, 2, 5)):
            metadata = MimicPolicy(assets, names, live=live).metadata
            for key, value in (
                ("reference_stride", str(wrong)),
                ("goal_frame_stride", str(wrong)),
                ("goal_frame_offsets", "0,2,4,6,8,10,12,14,16,19"),
                ("reference_frames", "2"),
                ("requires_odometry", "true"),
                ("goal_terms", "command,motion_anchor_ori_b"),
            ):
                with self.subTest(key=key, live=live), patch("hunter_sim.policies.cpu_session") as load:
                    session = load.return_value
                    session.get_modelmeta.return_value.custom_metadata_map = {
                        **metadata,
                        key: value,
                    }
                    with self.assertRaisesRegex(ValueError, f"s{stride}"):
                        MimicPolicy(assets, names, live=live)

    def test_action_limits_and_history(self):
        for limit in (None, 10.0):
            with self.subTest(limit=limit):
                policy = AmpPolicy(DeployAssets(DEFAULT_DEPLOY))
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

    def test_bundled_robot(self):
        assets = DeployAssets(DEFAULT_DEPLOY)
        count = 25
        sim = Simulation(assets)
        self.assertEqual(sim.model.nu, count)
        self.assertEqual(sim.amp.names, sim.mimic.names)
        self.assertEqual(
            sim.amp.names, tuple(sim.model.actuator(i).name for i in sim.actuators)
        )
        self.assertEqual(sim.amp.history.shape, (4, 9 + 3 * count))
        self.assertEqual(sim.amp.metadata["robot"], assets.body_robot)
        self.assertEqual(
            sim.amp.metadata["run_path"], "Hunter130-AMP-Flat/model_20000.pt"
        )
        self.assertRegex(sim.amp.metadata["source_sha256"], r"^[0-9a-f]{64}$")
        for policy, stride in ((sim.mimic, 5), (sim.mocap_policy, 2)):
            self.assertEqual(policy.names, sim.amp.names)
            self.assertEqual(policy.metadata["robot"], assets.robot)
            self.assertEqual(policy.metadata["checkpoint_step"], "350000")
            self.assertIn(f"-s{stride}-", policy.metadata["run_path"])
            self.assertEqual(policy.session.get_inputs()[0].shape, [1, 671])
            np.testing.assert_array_equal(policy.offsets, np.arange(10) * stride)
        for key, expected in {
            "amp": "2a7314b6c61a6cd564d8162ded2df74832468d0b221cb5520dd9b3291817ef42",
            "mimic": "9c46525c123eed66f8e05e00f5eba40d7d816e2ca56241d2a8b733e1023f03fe",
            "mocap": "8e5dc956c9f82ba32ecacdea9f9f13b7c44215414b2a11535150b70b6ca69b8d",
        }.items():
            with assets.policy(key).open("rb") as model:
                self.assertEqual(hashlib.file_digest(model, "sha256").hexdigest(), expected)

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
        session = sim.mocap_policy.session = Mock(wraps=sim.mocap_policy.session)
        sim.start_mocap(neutral)
        np.testing.assert_allclose(sim.mocap.reference_times, np.arange(10) * 0.04)
        for _ in range(50):
            frame = PoseFrame(neutral.rotations, sim.data.time)
            sim.mocap.capture(frame)
            sim.step(command, frame, now=frame.received_at)
        self.assertFalse(sim.mocap.buffering)
        self.assertEqual(session.run.call_count, 50)
        obs = session.run.call_args.args[1]["obs"][0]
        np.testing.assert_array_equal(obs[-90:-60], 0)
        sim.stop_mocap()
        self.assertEqual(sim.mocap_return.position.shape[1], count)
        for _ in range(len(sim.mocap_return.position)):
            sim.step(command)
        self.assertIsNone(sim.mocap_return)
        self.assertEqual(session.run.call_count, 150)
        self.assertEqual(sim.recoveries, 0)
        self.assertTrue(np.isfinite(sim.data.ctrl).all())


    def test_live_translation_uses_reference_frame(self):
        sim = Simulation(DeployAssets(DEFAULT_DEPLOY))
        session = sim.mocap_policy.session = Mock(wraps=sim.mocap_policy.session)
        rotations = dict.fromkeys(BONES, (1, 0, 0, 0))
        sim.start_mocap(PoseFrame(rotations, 0., {"Hips": (0., 1., 0.)}))
        for i in range(1, 40):
            frame = PoseFrame(rotations, i * .02, {"Hips": (0., 1., .002 * i)})
            sim.step(np.zeros(3), frame, now=frame.received_at)
        path = session.run.call_args.args[1]["obs"][0, -90:-60].reshape(10, 3)
        np.testing.assert_array_equal(path[0], 0)
        self.assertGreater(path[-1, 0], .03)
        self.assertLess(path[-1, 0], .037)
        self.assertEqual(sim.recoveries, 0)
