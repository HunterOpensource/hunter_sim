import unittest
from dataclasses import replace
from unittest.mock import Mock

import numpy as np

from hunter_sim.assets import DEFAULT_DEPLOY, ROBOT_LABELS, DeployAssets
from hunter_sim.dances import Dance, DancePlayback, available_dances
from hunter_sim.policies import StandTransition
from hunter_sim.simulation import Simulation


class DanceTests(unittest.TestCase):
    def test_s2_reference_input_during_playback_and_return(self):
        sim = Simulation(DeployAssets(DEFAULT_DEPLOY))
        sim.start_dance(available_dances(sim.assets.body_robot)[0])
        session = sim.mimic.session = Mock(wraps=sim.mimic.session)
        count = len(sim.joint_names)

        def check_step(motion):
            frame = motion.index
            indices = np.minimum(frame + np.arange(0, 20, 2), len(motion.position) - 1)
            joints = np.column_stack(
                (motion.position[indices], motion.velocity[indices])
            )
            rotations = sim.rotation.T @ motion.rotation[indices]
            sim.step(np.zeros(3))
            self.assertEqual(motion.index, frame + 1)
            obs = session.run.call_args.args[1]["obs"][0]
            np.testing.assert_allclose(obs[6 + 3 * count : -60], joints.ravel())
            np.testing.assert_allclose(obs[-60:], rotations[:, :, :2].ravel())

        motion = sim.dance.motion
        motion.index = sim.dance.intro_frames
        check_step(motion)
        check_step(motion)
        sim.stop_dance()
        plan = sim.mocap_return
        check_step(plan)
        plan.index = len(plan.position) - 4
        check_step(plan)

    def test_backflip_hands_off_to_walking_without_a_second_squat(self):
        sim = Simulation(DeployAssets(DEFAULT_DEPLOY))
        clip = next(
            d for d in available_dances(sim.assets.body_robot) if d.key == "backflip"
        )
        knees = [
            sim.joint_names.index(f"{side}_knee_joint") for side in ("left", "right")
        ]
        for replay in (False, True):
            with self.subTest(replay=replay):
                sim.reset()
                before = sim.recoveries
                sim.start_dance(replace(clip, replay=replay))
                count = sim.dance.intro_frames + clip.frames
                for _ in range(count):
                    sim.step(np.zeros(3))
                self.assertIsNone(sim.dance)
                self.assertIsNone(sim.mocap_return)
                np.testing.assert_allclose(
                    sim.amp.stand + sim.amp.scale * sim.amp.actions,
                    sim.data.ctrl[sim.actuators],
                    atol=1e-6,
                )
                for _ in range(100):
                    sim.step(np.zeros(3))
                    self.assertLess(
                        sim.data.qpos[sim.qpos[knees]].max(), np.deg2rad(30)
                    )
                self.assertEqual(sim.recoveries, before)

        sim.start_dance(clip)
        sim.stop_dance()
        self.assertIsNotNone(sim.mocap_return)

    def test_low_or_inverted_pose_must_match_the_current_reference(self):
        rotations = np.tile(np.eye(3), (22, 1, 1))
        inverted = np.diag([1.0, -1.0, -1.0])
        rotations[12:15] = inverted
        levels = np.full(20, 0.68)
        levels[3:6] = 0.25
        zeros = np.zeros((22, 25))
        motion = StandTransition(zeros, zeros, rotations)
        playback = DancePlayback(Dance("test", "test", 20, 50), motion, None, 2, levels)
        motion.index = 1
        self.assertFalse(playback.matches_pose(0.25, np.eye(3)))
        motion.index = 7
        self.assertTrue(playback.matches_pose(0.24, np.eye(3)))
        self.assertFalse(playback.matches_pose(0.05, np.eye(3)))
        self.assertFalse(playback.matches_pose(0.25, inverted))
        motion.index = 14
        self.assertTrue(playback.matches_pose(0.7, inverted))
        self.assertFalse(playback.matches_pose(0.22, inverted))
        motion.index = 22
        self.assertFalse(playback.matches_pose(0.7, inverted))
        self.assertFalse(playback.matches_pose(0.25, np.eye(3)))

    def test_full_takes_and_return_to_walking(self):
        for robot in ROBOT_LABELS:
            self.check_robot(robot)

    def check_robot(self, robot):
        sim = Simulation(DeployAssets(DEFAULT_DEPLOY, robot))
        choices = available_dances(sim.assets.body_robot)
        self.assertEqual(len({clip.key for clip in choices}), 11)
        self.assertIn("backflip", {clip.key for clip in choices})
        for kind in ("舞蹈", "武术"):
            self.assertEqual(sum(c.title.startswith(kind) for c in choices), 5)
        self.assertTrue(all(c.compare and not c.replay for c in choices))
        dances = choices + [
            replace(clip, replay=True) for clip in choices if clip.compare
        ]
        for dance in dances:
            with self.subTest(robot=robot, dance=dance.key, replay=dance.replay):
                sim.reset((0.8, -0.3))
                before = sim.recoveries
                sim.start_dance(dance)
                playback = sim.dance
                self.assertEqual(playback.translation is not None, dance.replay)
                if dance.replay:
                    np.testing.assert_allclose(playback.translation[0], sim.root[:3])
                self.assertEqual(len(playback.motion.position[0]), len(sim.actuators))
                min_up = 1.0
                for _ in range(len(playback.motion.position) + 100):
                    sim.step(np.zeros(3))
                    min_up = min(min_up, sim.rotation[2, 2])
                if dance.key == "backflip":
                    self.assertLess(min_up, -0.8)
                self.assertGreater(sim.rotation[2, 2], 0.9)
                self.assertGreater(sim.root[2], 0.85 * sim.stand_height)
                self.assertEqual(playback.motion.index, len(playback.motion.position))
                self.assertAlmostEqual(playback.elapsed, dance.duration, delta=0.02)
                self.assertIsNone(sim.dance)
                self.assertIsNone(sim.mocap_return)
                self.assertEqual(sim.recoveries, before)
                self.assertTrue(np.isfinite(sim.data.ctrl).all())
