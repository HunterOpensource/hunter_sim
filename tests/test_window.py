"""Rendering and desktop receiver regressions. No physical serial device needed."""

import os
import struct
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QProcess
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QScrollArea, QSlider

from hunter_sim.__main__ import configure_opengl
from hunter_sim.assets import DEFAULT_DEPLOY, DeployAssets
from hunter_sim.dexhand import DEXHAND_ROBOT
from hunter_sim.simulation import Simulation
from hunter_sim.theme import STYLESHEET
from hunter_sim.viewport import RenderPose
from hunter_sim.window import Key, MainWindow


class RenderPoseTests(unittest.TestCase):
    def test_interpolated_pose_leaves_simulation_untouched(self):
        sim = Simulation(DeployAssets(DEFAULT_DEPLOY))
        pose = RenderPose(sim)
        sim.reset(xy=(1, 2), orientation=(0, 0, 0, 1))
        current = sim.data.qpos.copy()
        halfway = pose.interpolate(sim.data, 0.5)
        np.testing.assert_allclose(halfway.xpos[sim.pelvis, :2], [0.5, 1])
        self.assertAlmostEqual(np.linalg.norm(halfway.qpos[3:7]), 1)
        np.testing.assert_array_equal(sim.data.qpos, current)
        end = pose.interpolate(sim.data, 1)
        np.testing.assert_allclose(end.geom_xpos, sim.data.geom_xpos, atol=1e-12)
        np.testing.assert_allclose(end.light_xdir, sim.data.light_xdir, atol=1e-12)


@unittest.skipUnless(
    os.getenv("HUNTER_SIM_TEST_GL") == "1", "requires an OpenGL desktop"
)
class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_opengl()
        cls.app = QApplication.instance() or QApplication([])
        cls.sim = Simulation(DeployAssets(DEFAULT_DEPLOY))

    def setUp(self):
        with patch("hunter_sim.window.serial_ports", return_value=[]):
            self.window = MainWindow(self.sim)
        self.addCleanup(self.window.close)
        self.window.timer.stop()

    def test_sidebar_fits_in_small_window(self):
        window = self.window
        window.setStyleSheet(STYLESHEET)
        window.resize(860, 560)
        window.show()
        scroll = window.findChild(QScrollArea)
        self.assertEqual(window.mode_tabs.count(), 4)
        for index in range(window.mode_tabs.count()):
            window.mode_tabs.setCurrentIndex(index)
            QTest.qWait(50)
            self.assertLessEqual(scroll.widget().width(), scroll.viewport().width())
            self.assertEqual(window.radio_card.isVisible(), index == window.radio_tab)
            self.assertEqual(
                window.movement_card.isVisible(), index == window.keyboard_tab
            )
            self.assertTrue(
                window.mode_tabs.rect().contains(window.mode_tabs.tabRect(index))
            )
        window.set_paused(True)
        with patch.object(window.viewport, "present") as present:
            window.tick()
            present.assert_not_called()

    def test_keyboard_command_readout_location_pause_and_reset(self):
        window, sim = self.window, self.sim
        self.addCleanup(sim.reset)
        sim.reset()
        for value in window.command_values:
            self.assertTrue(window.movement_card.isAncestorOf(value))
        sim.step(np.array([1.6, -1, 2.4]), keyboard=True)
        window.update_status()
        self.assertEqual(
            [v.text() for v in window.command_values], ["+0.32", "-0.20", "+0.48"]
        )
        window.set_paused(True)
        self.assertEqual(
            [v.text() for v in window.command_values], ["+0.32", "-0.20", "+0.48"]
        )
        window.reset_scene()
        self.assertEqual([v.text() for v in window.command_values], ["0.00"] * 3)

    def test_glove_only_in_dexhand_mocap_modes(self):
        self.window.mode_tabs.setCurrentIndex(self.window.mocap_tab)
        self.assertTrue(self.window.glove_card.isHidden())
        with patch.object(self.window.glove, "listen") as listen:
            self.window.toggle_glove()
            listen.assert_not_called()

        sim = Simulation(DeployAssets(DEFAULT_DEPLOY, DEXHAND_ROBOT))
        window = MainWindow(sim)
        self.addCleanup(window.close)
        window.timer.stop()
        window.glove_port.setMinimum(0)
        window.glove_port.setValue(0)  # Let the OS choose an unused loopback port.

        def check_inactive():
            self.assertTrue(window.glove_card.isHidden())
            self.assertIsNone(window.glove.server)
            self.assertFalse(window.glove_hands)
            np.testing.assert_array_equal(sim.data.ctrl[sim.hand_ids], 0)
            with patch.object(window.glove, "listen") as listen:
                window.toggle_glove()
                listen.assert_not_called()

        check_inactive()
        window.mode_tabs.setCurrentIndex(window.mocap_tab)
        self.assertFalse(window.glove_card.isHidden())
        window.glove_button.click()
        self.assertIsNotNone(window.glove.server)
        points = [[0, 0, 0]] + [
            [0.02 * (finger - 2), 0.06 + 0.02 * joint, 0.01 * joint]
            for finger in range(5)
            for joint in range(4)
        ]
        hand = {"enabled": True, "connected": True, "mediapipe": points}
        with patch.object(window.glove, "poll", return_value={"left": hand}):
            window.poll_glove(1.0)
        self.assertIn("left", window.glove_hands)
        self.assertTrue(np.any(sim.data.ctrl[sim.hand_ids]))
        window.mode_tabs.setCurrentIndex(window.dance_tab)
        check_inactive()

        window.mode_tabs.setCurrentIndex(window.radio_tab)
        check_inactive()
        window.apply_radio_mode(5)  # CH7
        self.assertFalse(window.glove_card.isHidden())
        window.glove_button.click()
        self.assertIsNotNone(window.glove.server)
        sim.set_hand_targets({"right_hand_finger_2": 0.6})
        window.apply_radio_mode(3)  # CH5
        check_inactive()
        window.mode_tabs.setCurrentIndex(window.mocap_tab)
        self.assertIsNone(window.glove.server)

    def test_keyboard_fixed_speeds_and_opposite_pairs(self):
        window = self.window
        self.assertFalse(window.movement_card.findChildren(QSlider))
        for keys, expected in (
            ("W", [1.6, 0, 0]),
            ("S", [-1, 0, 0]),
            ("A", [0, 1, 0]),
            ("D", [0, -1, 0]),
            ("WAQ", [1.6 / np.sqrt(2), 1 / np.sqrt(2), 2.4]),
            ("SDE", [-1 / np.sqrt(2), -1 / np.sqrt(2), -2.4]),
            ("Q", [0, 0, 2.4]),
            ("WSDQ", [0, 0, 0]),
            ("WAD", [0, 0, 0]),
            ("SQE", [0, 0, 0]),
        ):
            window.pressed_keys = {Key(ord(key)) for key in keys}
            np.testing.assert_allclose(window.requested_velocity(), expected)

    def test_keyboard_brake_reversal_and_short_chord(self):
        window, sim = self.window, self.sim
        sim.reset()
        self.addCleanup(sim.reset)
        self.enterContext(patch.object(window.viewport, "present"))
        self.enterContext(patch("hunter_sim.window.perf_counter", return_value=1.0))
        window.last_tick = 1.0

        def advance(steps=1):
            for _ in range(steps):
                window.accumulated = 0.02
                window.tick()

        QTest.keyPress(window, Key.Key_W)
        advance(5)
        np.testing.assert_allclose(sim.command, [1.6, 0, 0])
        self.assertEqual(window.command_values[0].text(), "+1.60")
        QTest.keyRelease(window, Key.Key_W)
        advance()
        self.assertGreater(sim.command[0], 0)
        advance(3)
        np.testing.assert_allclose(sim.command, 0, atol=1e-12)
        QTest.keyPress(window, Key.Key_Up)
        QTest.keyPress(window, Key.Key_E)
        advance(5)
        QTest.keyPress(window, Key.Key_S)
        advance()
        np.testing.assert_array_equal(sim.amp.history[-1, 6:9], [0, 0, 0])
        self.assertEqual([v.text() for v in window.command_values], ["0.00"] * 3)
        window.update_status()
        self.assertIn("急停", window.scene_mode.text())
        advance(3)
        np.testing.assert_array_equal(sim.command, [0, 0, 0])
        QTest.keyRelease(window, Key.Key_Up)
        advance(5)
        np.testing.assert_allclose(sim.command, [-1, 0, -2.4])
        QTest.keyClick(window, Key.Key_W)
        advance()
        np.testing.assert_array_equal(sim.command, [0, 0, 0])
        advance()
        self.assertLess(sim.command[0], 0)
        window.set_button(Key.Key_W, True)
        advance()
        np.testing.assert_array_equal(sim.command, [0, 0, 0])
        window.clear_input()
        self.assertFalse(window.stop_pending)

    def select_port(self, *, accessible=False):
        self.enterContext(patch("hunter_sim.window.is_usb_port", return_value=True))
        self.enterContext(patch("hunter_sim.radio.is_usb_port", return_value=True))
        self.enterContext(patch("hunter_sim.window.os.path.isfile", return_value=True))
        self.access = self.enterContext(
            patch("hunter_sim.window.os.access", return_value=accessible)
        )
        self.start = self.enterContext(patch.object(QProcess, "start"))
        window = self.window
        window.mode_tabs.setCurrentIndex(window.radio_tab)
        self.assertFalse(window.radio_button.isEnabled())
        with patch("hunter_sim.window.serial_ports", return_value=["/dev/ttyUSB2"]):
            window.radio_refresh.click()
        self.assertEqual(window.radio_port.currentIndex(), -1)
        self.assertFalse(window.radio_port.isEditable())
        window.radio_port.setCurrentIndex(0)
        window.radio_port.activated.emit(0)

    def test_authorize_on_selection(self):
        window = self.window
        self.select_port()
        self.start.assert_called_once()
        self.assertEqual(self.start.call_args.args[0], "/usr/bin/pkexec")
        self.assertEqual(self.start.call_args.args[1][-1], "/dev/ttyUSB2")
        self.assertFalse(window.radio_refresh.isEnabled())
        self.assertFalse(window.radio_button.isEnabled())
        self.access.return_value = True
        window.radio_auth.finished.emit(0, QProcess.ExitStatus.NormalExit)
        self.assertIsNone(window.radio_auth)
        self.assertTrue(window.radio_button.isEnabled())
        self.assertFalse(window.radio.listening)
        self.assertEqual(window.radio_status.text(), "串口已就绪")

        master = self.start_receiver()
        self.send_mode(master, 5)
        self.assertTrue(window.radio_driving)
        np.testing.assert_array_equal(window.requested_velocity(), [2, 0, 0])
        window.radio_button.click()
        self.assertFalse(window.radio.listening)
        self.assertFalse(window.keyboard_enabled)
        np.testing.assert_array_equal(window.requested_velocity(), [0, 0, 0])
        window.mode_tabs.setCurrentIndex(window.keyboard_tab)
        self.assertTrue(window.keyboard_enabled)

    def start_receiver(self):
        # Redirect the selected node to a PTY, keeping the real serial setup and poll.
        window = self.window
        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        with patch("hunter_sim.radio.os.open", return_value=os.dup(slave)):
            window.radio_button.click()
        self.assertTrue(window.radio.listening)
        self.assertFalse(window.radio_port.isEnabled())
        return master

    def send_mode(self, master, channel):
        channels = [1500, 1500, 2000, 1500, 1000, 1000, 1000, 1000]
        channels[channel] = 2000
        os.write(master, struct.pack("<BB8H14x", 0x20, 0x40, *channels))
        self.window.poll_radio(1.0)
        self.assertEqual(self.window.mode_tabs.currentIndex(), self.window.radio_tab)

    def test_radio_amp_ranges_and_readout(self):
        self.select_port(accessible=True)
        window = self.window
        master = self.start_receiver()
        for sticks, expected in (
            ((1000, 2000, 1000), [2, 1, 3]),
            ((2000, 1000, 2000), [-1, -1, -3]),
            ((1250, 1750, 1750), [1, -0.5, 1.5]),
            ((1750, 1250, 1250), [-0.5, 0.5, -1.5]),
            ((1450, 1550, 1500), [0, 0, 0]),
        ):
            turn, forward, side = sticks
            channels = [turn, 1500, forward, side, 1000, 2000, 1000, 1000]
            os.write(master, struct.pack("<BB8H14x", 0x20, 0x40, *channels))
            window.poll_radio(1.0)
            window.update_radio_status()
            np.testing.assert_array_equal(window.requested_velocity(), expected)
            for axis, value in zip(("vx", "vy", "wz"), expected):
                self.assertIn(f"{axis} {value:+.2f}", window.radio_readout.text())

    def test_radio_modes_never_switch_tabs_or_take_keyboard_input(self):
        window = self.window
        self.addCleanup(self.sim.reset)
        window.pressed_keys.add(Key.Key_W)
        self.select_port(accessible=True)
        self.assertFalse(window.active_keys())
        master = self.start_receiver()
        self.send_mode(master, 4)
        self.assertFalse(window.keyboard_enabled)
        self.assertFalse(window.radio_driving)
        self.send_mode(master, 6)
        self.assertFalse(window.dance_card.isHidden())
        dance = self.sim.dance
        self.assertIsNotNone(dance)
        self.send_mode(master, 6)
        self.assertIs(self.sim.dance, dance)
        self.send_mode(master, 7)
        self.assertIsNone(self.sim.dance)
        self.assertTrue(window.dance_card.isHidden())
        self.assertFalse(window.mocap_card.isHidden())
        self.send_mode(master, 5)
        self.assertTrue(window.mocap_card.isHidden())
        window.poll_radio(2.0)
        self.assertFalse(window.radio_driving)
        self.assertFalse(window.keyboard_enabled)
        window.mode_tabs.setCurrentIndex(window.dance_tab)
        self.assertFalse(window.radio.listening)
        self.assertIsNone(window.radio_mode)
        self.assertIsNone(window.radio_command)
        window.mode_tabs.setCurrentIndex(window.radio_tab)
        self.assertFalse(window.radio.listening)

    def test_switching_tabs_cancels_pending_start(self):
        window = self.window
        self.select_port(accessible=True)
        with patch.object(
            window.radio, "listen", side_effect=PermissionError
        ) as listen:
            window.radio_button.click()
            window.mode_tabs.setCurrentIndex(window.keyboard_tab)
            window.mode_tabs.setCurrentIndex(window.radio_tab)
            window.radio_auth.finished.emit(0, QProcess.ExitStatus.NormalExit)
            listen.assert_called_once()
        self.assertFalse(window.radio.listening)

    def test_unplug_during_authorization(self):
        self.select_port()
        with patch("hunter_sim.window.is_usb_port", return_value=False):
            self.window.radio_auth.finished.emit(0, QProcess.ExitStatus.NormalExit)
        self.assertIn("断开", self.window.radio_status.text())
        self.assertFalse(self.window.radio.listening)

    def test_cancel_or_missing_agent_unlocks_controls(self):
        window = self.window
        self.select_port()
        window.radio_auth.finished.emit(126, QProcess.ExitStatus.NormalExit)
        self.assertIn("取消", window.radio_status.text())
        self.assertTrue(window.radio_port.isEnabled())
        window.radio_port.activated.emit(0)
        window.radio_auth.errorOccurred.emit(QProcess.ProcessError.FailedToStart)
        self.assertIn("pkexec", window.radio_status.text())
        self.assertTrue(window.radio_refresh.isEnabled())

    def test_access_lost_after_selection_retries_once(self):
        window = self.window
        self.select_port(accessible=True)
        self.start.assert_not_called()
        with patch.object(
            window.radio, "listen", side_effect=PermissionError
        ) as listen:
            window.radio_button.click()
            window.radio_auth.finished.emit(0, QProcess.ExitStatus.NormalExit)
            self.assertEqual(listen.call_count, 2)
            listen.assert_called_with("/dev/ttyUSB2", 115200)
        self.start.assert_called_once()
        self.assertTrue(window.radio_button.isEnabled())
