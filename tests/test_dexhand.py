import unittest
from dataclasses import replace

import numpy as np

from hunter_sim.assets import DEFAULT_DEPLOY, DeployAssets
from hunter_sim.dances import DANCES
from hunter_sim.dexhand import DEXHAND_ROBOT
from hunter_sim.rebocap import BONES, PoseFrame
from hunter_sim.simulation import Simulation


class DexHandTests(unittest.TestCase):
    def test_independent_targets_across_body_modes(self):
        sim = Simulation(DeployAssets(DEFAULT_DEPLOY, DEXHAND_ROBOT))
        self.assertEqual(sim.model.nu, 71)
        self.assertEqual(sim.amp.names, sim.mimic.names)
        self.assertEqual(len(sim.actuators), 29)
        self.assertEqual(len(sim.hand_actuators), 42)
        self.assertTrue(set(sim.actuators).isdisjoint(sim.hand_ids))

        left = "left_hand_finger_2"
        right = "right_hand_finger3_3"
        sim.set_hand_targets({left: 0.6, right: 0.45})
        expected = sim.data.ctrl[sim.hand_ids].copy()
        zero = np.zeros(3)
        for _ in range(75):
            sim.step(zero)
        self.assertAlmostEqual(sim.data.joint(left).qpos[0], 0.6, delta=0.1)
        self.assertAlmostEqual(sim.data.joint(right).qpos[0], 0.45, delta=0.1)

        # Include hand positions to exercise palm contact tracking as well as IMU poses.
        rotations = dict.fromkeys(BONES, (1, 0, 0, 0))
        positions = {
            side + bone: (sign * length, 0, 0)
            for side, sign in (("Right", 1), ("Left", -1))
            for bone, length in (("UpperArm", 0.12), ("LowerArm", 0.23), ("Hand", 0.24))
        }
        sim.start_mocap(PoseFrame(rotations, sim.data.time, positions))
        for _ in range(50):
            frame = PoseFrame(rotations, sim.data.time, positions)
            sim.mocap.capture(frame)
            sim.step(zero, frame)
        self.assertFalse(sim.mocap.buffering)
        np.testing.assert_array_equal(sim.data.ctrl[sim.hand_ids], expected)

        sim.start_dance(replace(DANCES[0], replay=True))
        sim.set_hand_targets({left: 2.0})
        sim.step(zero)
        self.assertAlmostEqual(sim.data.joint(left).qpos[0], 1.57)
        self.assertAlmostEqual(sim.data.joint(right).qpos[0], 0.45)
        sim.stop_dance()
        ctrl = sim.data.ctrl.copy()
        self.assertAlmostEqual(ctrl[sim.hand_actuators[left]], 1.57)
        with self.assertRaises(KeyError):
            sim.set_hand_targets({left: 0, "left_elbow_joint": 1})
        with self.assertRaises(ValueError):
            sim.set_hand_targets({left: 0, right: float("nan")})
        np.testing.assert_array_equal(sim.data.ctrl, ctrl)
        sim.reset()
        np.testing.assert_array_equal(sim.data.ctrl[sim.hand_ids], 0)
        self.assertEqual(sim.recoveries, 0)
