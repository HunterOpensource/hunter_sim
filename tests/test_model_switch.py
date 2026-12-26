"""Run the desktop regression with HUNTER_SIM_TEST_GL=1 in an OpenGL session."""

import os
import unittest
from time import monotonic

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from hunter_sim.__main__ import configure_opengl
from hunter_sim.assets import DEFAULT_DEPLOY, DeployAssets
from hunter_sim.simulation import Simulation
from hunter_sim.window import MainWindow


@unittest.skipUnless(
    os.getenv("HUNTER_SIM_TEST_GL") == "1", "requires an OpenGL desktop"
)
class ModelSwitchTests(unittest.TestCase):
    def test_full_mesh_upload_and_cached_return(self):
        configure_opengl()
        app = QApplication.instance() or QApplication([])
        window = MainWindow(Simulation(DeployAssets(DEFAULT_DEPLOY)))
        window.show()
        self.addCleanup(window.close)
        window.timer.stop()
        app.processEvents()
        viewport = window.viewport
        original = window.sim
        original_renderer = viewport.render_context
        original.root[0] = 2.0

        selector = window.robot_selector
        self.assertEqual(selector.currentData(), "hunter130")
        self.assertEqual(original.model.nu, 25)
        selector.setCurrentIndex(selector.findData("hunter130s"))
        self.assertIsNotNone(window.loader)
        self.assertIs(window.sim, original)
        deadline = monotonic() + 60
        while window.loader and monotonic() < deadline:
            QTest.qWait(20)
        self.assertIsNone(window.loader)
        window.timer.stop()
        selected = window.sim
        self.assertEqual(selected.model.nu, 29)
        self.assertEqual(selected.model.mesh_facenum.sum(), selected.model.nmeshface)

        selector.setCurrentIndex(selector.findData("hunter130"))
        self.assertIsNone(window.loader)
        self.assertIs(window.sim, original)
        self.assertIs(viewport.render_context, original_renderer)
        self.assertEqual(window.sim.root[0], 0)
        selector.setCurrentIndex(selector.findData("hunter130s"))
        self.assertIs(window.sim, selected)

        # Compare the staged uploads with MuJoCo's regular full-model renderer.
        app.processEvents()
        actual = viewport.grabFramebuffer()
        self.assertFalse(actual.isNull())
        viewport.evict_cached()
        viewport.makeCurrent()
        try:
            viewport.render_context.free()
            viewport.render_context = viewport.create_context(selected.model)
        finally:
            viewport.doneCurrent()
        self.assertEqual(actual, viewport.grabFramebuffer())
