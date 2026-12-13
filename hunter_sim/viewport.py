"""MuJoCo rendering and mouse interaction for the Qt viewport."""

import logging

import mujoco as mj
import numpy as np
from PySide6.QtCore import QPointF, Qt, QThread, Signal
from PySide6.QtGui import QMouseEvent, QOffscreenSurface, QOpenGLContext, QWheelEvent
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from .assets import DeployAssets
from .simulation import MAX_PULL_FORCE, Simulation

# The Qt widget renders to its own framebuffer, so copy MuJoCo's offscreen
# buffer to it on the GPU instead of routing frame pixels through Python.
GL_READ_FRAMEBUFFER = 0x8CA8
GL_DRAW_FRAMEBUFFER = 0x8CA9
GL_FRAMEBUFFER = 0x8D40
GL_COLOR_BUFFER_BIT = 0x4000
GL_NEAREST = 0x2600
GL_SCISSOR_TEST = 0x0C11
LOOK_HEIGHT = 0.57
LOGGER = logging.getLogger(__name__)


class RenderPose:
    """Interpolate the two latest policy poses without changing the physics state."""

    def __init__(self, sim: Simulation):
        self.model = sim.model
        self.data = mj.MjData(sim.model)
        self.previous = sim.data.qpos.copy()
        self.delta = np.empty(sim.model.nv)

    def interpolate(self, current: mj.MjData, fraction: float) -> mj.MjData:
        # MuJoCo integrates the floating base quaternion on the unit sphere.
        model, data = self.model, self.data
        mj.mj_differentiatePos(model, self.delta, 1.0, self.previous, current.qpos)
        data.qpos[:] = self.previous
        mj.mj_integratePos(model, data.qpos, self.delta, fraction)
        mj.mj_kinematics(model, data)
        mj.mj_camlight(model, data)
        return data


class RobotLoader(QThread):
    """Prepare a cold model while the widget owning its GL context is hidden."""

    def __init__(self, assets: DeployAssets, viewport: "Viewport"):
        super().__init__(viewport)
        self.assets = assets
        self.simulation = None
        self.renderer = None
        self.error = ""
        self.cancelled = False
        self.gl = None
        self.surface = None
        context = viewport.context()
        if (
            context
            and viewport.render_context
            and QOpenGLContext.supportsThreadedOpenGL()
        ):
            self.surface = QOffscreenSurface(context.screen())
            self.surface.setFormat(context.format())
            self.surface.create()
            if self.surface.isValid():
                viewport.doneCurrent()
                if context.moveToThread(self):
                    self.gl = context

    def cancel(self) -> None:
        self.cancelled = True
        self.requestInterruption()

    def run(self) -> None:
        try:
            if self.isInterruptionRequested():
                return
            self.simulation = Simulation(self.assets)
            if (
                self.gl
                and not self.isInterruptionRequested()
                and self.gl.makeCurrent(self.surface)
            ):
                model = self.simulation.model
                # MjrContext uploads every face in one Python constructor call.
                # Allocate its display lists first, then upload each original mesh.
                # Only this thread can see the new model until preparation finishes.
                face_counts = model.mesh_facenum.copy()
                try:
                    model.mesh_facenum[:] = 0
                    self.renderer = Viewport.create_context(model)
                finally:
                    model.mesh_facenum[:] = face_counts
                for mesh in range(model.nmesh):
                    if self.isInterruptionRequested():
                        break
                    mj.mjr_uploadMesh(model, self.renderer, mesh)
        except Exception as error:
            LOGGER.exception("后台加载 %s 失败", self.assets.label)
            self.error = str(error) or type(error).__name__
            if self.renderer:
                self.renderer.free()
                self.renderer = None
        finally:
            if self.gl:
                self.gl.doneCurrent()
                self.gl.moveToThread(self.thread())


class Viewport(QOpenGLWidget):
    follow_changed = Signal(bool)
    renderer_failed = Signal(str)

    def __init__(self, simulation: Simulation):
        super().__init__()
        self.sim = simulation
        self.pose = RenderPose(simulation)
        self.frame_data = simulation.data
        self.setMinimumSize(420, 310)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setObjectName("robotViewport")
        self.setAccessibleName(f"{simulation.assets.label} 三维仿真视窗")

        self.camera = mj.MjvCamera()
        self.options = mj.MjvOption()
        self.options.geomgroup[3] = 0  # Robot collision geometry.
        self.options.sitegroup[:] = 0
        self.scene = mj.MjvScene(self.sim.model, maxgeom=1000)
        self.scene.flags[mj.mjtRndFlag.mjRND_FOG] = True
        self.render_context = None
        self.cached: tuple[Simulation, mj.MjrContext | None] | None = None
        self.rendered = False
        self.error_reported = False
        self.perturb = mj.MjvPerturb()
        self.following = True
        self.pull_enabled = True
        self.mouse_button = Qt.MouseButton.NoButton
        self.last_pointer = QPointF()
        self.reset_camera()

    @property
    def dragging_robot(self) -> bool:
        return self.sim.pull is not None

    def initializeGL(self) -> None:
        try:
            self.render_context = self.create_context(self.sim.model)
            self.context().aboutToBeDestroyed.connect(self.release_gl)
        except (mj.FatalError, RuntimeError, TypeError, ValueError) as error:
            self.report_error(str(error))

    @staticmethod
    def create_context(model: mj.MjModel) -> mj.MjrContext:
        context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_100)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, context)
        return context

    def set_simulation(
        self, simulation: Simulation, context: mj.MjrContext | None = None
    ) -> None:
        scene = mj.MjvScene(simulation.model, maxgeom=1000)
        scene.flags[mj.mjtRndFlag.mjRND_FOG] = True
        if context is None and self.render_context is not None:
            self.makeCurrent()
            try:
                context = self.create_context(simulation.model)
            finally:
                self.doneCurrent()
        self.cancel_drag()
        self.evict_cached()
        self.cached = self.sim, self.render_context
        self.render_context = context
        self.sim = simulation
        self.pose = RenderPose(simulation)
        self.frame_data = simulation.data
        self.scene = scene
        self.rendered = False
        self.setAccessibleName(f"{simulation.assets.label} 三维仿真视窗")
        self.set_following(True)
        self.reset_camera()

    def discard_context(self, context: mj.MjrContext | None) -> None:
        if context is not None:
            self.makeCurrent()
            try:
                context.free()
            finally:
                self.doneCurrent()

    def evict_cached(self) -> None:
        if self.cached:
            self.discard_context(self.cached[1])
            self.cached = None

    def release_gl(self) -> None:
        self.evict_cached()
        if self.render_context is not None:
            self.discard_context(self.render_context)
            self.render_context = None
            self.rendered = False

    def report_error(self, detail: str) -> None:
        if not self.error_reported:
            self.error_reported = True
            self.renderer_failed.emit(detail)

    def paintGL(self) -> None:
        ctx = self.render_context
        if ctx is None or self.error_reported:
            return
        scale = self.devicePixelRatioF()
        width, height = round(self.width() * scale), round(self.height() * scale)
        if width <= 0 or height <= 0:
            return
        try:
            if width > ctx.offWidth or height > ctx.offHeight:
                mj.mjr_resizeOffscreen(
                    max(ctx.offWidth, width), max(ctx.offHeight, height), ctx
                )
            mj.mjv_updateScene(
                self.sim.model,
                self.frame_data,
                self.options,
                None,
                self.camera,
                mj.mjtCatBit.mjCAT_ALL,
                self.scene,
            )
            self.draw_pull()
            # Qt binds its own framebuffer before every paintGL call.
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, ctx)
            mj.mjr_render(mj.MjrRect(0, 0, width, height), self.scene, ctx)
            gl = self.context().extraFunctions()
            destination = self.defaultFramebufferObject()
            gl.glDisable(GL_SCISSOR_TEST)
            gl.glBindFramebuffer(GL_READ_FRAMEBUFFER, ctx.offFBO)
            gl.glBindFramebuffer(GL_DRAW_FRAMEBUFFER, destination)
            gl.glBlitFramebuffer(
                0,
                0,
                width,
                height,
                0,
                0,
                width,
                height,
                GL_COLOR_BUFFER_BIT,
                GL_NEAREST,
            )
            gl.glBindFramebuffer(GL_FRAMEBUFFER, destination)
            self.rendered = True
        except (mj.FatalError, RuntimeError, TypeError, ValueError) as error:
            self.report_error(str(error))

    def draw_pull(self) -> None:
        point = self.sim.pull_point()
        if point is None or self.sim.pull_strength < 1.0:
            return
        arrow = self.scene.geoms[self.scene.ngeom]
        self.scene.ngeom += 1
        kind = mj.mjtGeom.mjGEOM_ARROW
        color = np.array((1, 0.59, 0.30, 1), dtype=np.float32)
        mj.mjv_initGeom(arrow, kind, np.zeros(3), point, np.eye(3).ravel(), color)
        mj.mjv_connector(
            arrow,
            kind,
            0.012,
            point,
            point + (0.65 / MAX_PULL_FORCE) * self.sim.pull_force,
        )
        arrow.category = mj.mjtCatBit.mjCAT_DECOR
        arrow.emission = 0.35

    def reset_camera(self) -> None:
        self.camera.type = mj.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = (*self.sim.root[:2], LOOK_HEIGHT)
        self.camera.azimuth = 150
        self.camera.elevation = -15
        self.camera.distance = 2.83
        self.update()

    def set_following(self, following: bool) -> None:
        if self.following != following:
            self.following = following
            if following:
                self.camera.lookat[:] = (*self.sim.root[:2], LOOK_HEIGHT)
            self.follow_changed.emit(following)
            self.update()

    def capture_pose(self) -> None:
        self.pose.previous[:] = self.sim.data.qpos

    def sync_pose(self) -> None:
        """Skip interpolation across resets, pauses and other discontinuities."""
        self.capture_pose()
        self.frame_data = self.sim.data
        self.update()

    def present(self, elapsed: float, fraction: float) -> None:
        if self.dragging_robot:
            self.frame_data = self.sim.data
        else:
            self.frame_data = self.pose.interpolate(self.sim.data, fraction)
        if self.following and not self.dragging_robot:
            weight = 1 - np.exp(-7.0 * elapsed)
            self.camera.lookat[:2] += weight * (
                self.frame_data.xpos[self.sim.pelvis, :2] - self.camera.lookat[:2]
            )
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        button = event.button()
        if self.mouse_button != Qt.MouseButton.NoButton:
            return
        if button == Qt.MouseButton.RightButton and (
            not self.pull_enabled or not self.pick_robot(event.position())
        ):
            return
        if button not in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.RightButton,
        ):
            super().mousePressEvent(event)
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self.mouse_button = button
        self.last_pointer = event.position()
        cursor = (
            Qt.CursorShape.ClosedHandCursor
            if button == Qt.MouseButton.LeftButton
            else Qt.CursorShape.SizeAllCursor
        )
        self.setCursor(cursor)
        event.accept()

    def pick_robot(self, position: QPointF) -> bool:
        if not self.rendered:
            return False
        point = np.zeros(3)
        geom, flex, skin = (np.full(1, -1, dtype=np.int32) for _ in range(3))
        model, data = self.sim.model, self.sim.data
        body = mj.mjv_select(
            model,
            data,
            self.options,
            self.width() / self.height(),
            position.x() / self.width(),
            1.0 - position.y() / self.height(),
            self.scene,
            point,
            geom,
            flex,
            skin,
        )
        if body <= 0 or model.body_rootid[body] != self.sim.pelvis:
            return False
        self.sim.start_pull(body, point)
        self.perturb.select = body
        self.perturb.localpos[:] = self.sim.pull.local_point
        mj.mjv_initPerturb(model, data, self.scene, self.perturb)
        self.perturb.active = mj.mjtPertBit.mjPERT_TRANSLATE
        return True

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.mouse_button == Qt.MouseButton.NoButton:
            return
        delta = event.position() - self.last_pointer
        self.last_pointer = event.position()
        dx, dy = delta.x() / self.height(), delta.y() / self.height()
        if self.dragging_robot:
            previous = self.perturb.refpos.copy()
            mj.mjv_movePerturb(
                self.sim.model,
                self.sim.data,
                mj.mjtMouse.mjMOUSE_MOVE_H,
                dx,
                dy,
                self.scene,
                self.perturb,
            )
            self.sim.move_pull(self.perturb.refpos[:2] - previous[:2])
        else:
            action = mj.mjtMouse.mjMOUSE_ROTATE_V
            if self.mouse_button == Qt.MouseButton.MiddleButton:
                self.set_following(False)
                action = mj.mjtMouse.mjMOUSE_MOVE_V
            self.move_camera(action, dx, dy)
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == self.mouse_button:
            self.cancel_drag()
            event.accept()

    def cancel_drag(self) -> None:
        self.mouse_button = Qt.MouseButton.NoButton
        self.sim.end_pull()
        self.perturb.active = 0
        self.perturb.select = 0
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.update()

    def wheelEvent(self, event: QWheelEvent) -> None:
        angle = event.angleDelta().y()
        steps = angle / 120 if angle else event.pixelDelta().y() / 50
        self.move_camera(mj.mjtMouse.mjMOUSE_ZOOM, 0, 0.055 * steps)
        event.accept()

    def move_camera(self, action: mj.mjtMouse, dx: float, dy: float) -> None:
        mj.mjv_moveCamera(self.sim.model, action, dx, dy, self.camera)
        self.camera.distance = float(np.clip(self.camera.distance, 0.85, 9.0))
        self.camera.elevation = float(np.clip(self.camera.elevation, -85, 60))
        self.update()
