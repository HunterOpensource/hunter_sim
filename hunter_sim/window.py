"""Desktop presentation and operator controls."""

import logging
import os
from dataclasses import replace
from math import ceil, hypot
from time import perf_counter

import numpy as np
from PySide6.QtCore import QEvent, QProcess, QSignalBlocker, QSize, Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTabBar,
    QVBoxLayout,
    QWidget,
)

from .assets import ROBOT_LABELS, DeployAssets
from .dances import available_dances
from .glove_pose import HandRetargeter, glove_directions
from .glove_stream import DEFAULT_PORT as GLOVE_PORT
from .glove_stream import GloveReceiver
from .policies import POLICY_DT, AmpPolicy
from .radio import (
    BAUD_RATES,
    DEFAULT_BAUD,
    MODE_CHANNELS,
    MODE_LABELS,
    RadioCommand,
    RadioReceiver,
    is_usb_port,
    permission_args,
    serial_ports,
)
from .rebocap import DEFAULT_PORT, RebocapReceiver
from .simulation import KEYBOARD_SPEED, MAX_PULL_FORCE, Simulation
from .theme import app_icon, icon
from .viewport import RobotLoader, Viewport

LOGGER = logging.getLogger(__name__)
Key = Qt.Key
DIRECTIONS = (
    (Key.Key_Q, "Q", "左转", "↶"),
    (Key.Key_W, "W", "前进", "↑"),
    (Key.Key_E, "E", "右转", "↷"),
    (Key.Key_A, "A", "左移", "←"),
    (Key.Key_S, "S", "后退", "↓"),
    (Key.Key_D, "D", "右移", "→"),
)
ARROW_KEYS = {
    Key.Key_Up: Key.Key_W,
    Key.Key_Down: Key.Key_S,
    Key.Key_Left: Key.Key_A,
    Key.Key_Right: Key.Key_D,
}
OPPOSITE_KEYS = (
    {Key.Key_W, Key.Key_S},
    {Key.Key_A, Key.Key_D},
    {Key.Key_Q, Key.Key_E},
)
MOVEMENT_KEYS = {key for key, *_ in DIRECTIONS} | ARROW_KEYS.keys()


def label(text: str, role: str = "") -> QLabel:
    widget = QLabel(text)
    widget.setProperty("role", role)
    return widget


def radio_velocity(command: RadioCommand) -> tuple[float, float, float]:
    """Scale normalized iBUS axes to the AMP command ranges, preserving neutral."""
    longitudinal = AmpPolicy.MAX_FORWARD if command.vx >= 0 else AmpPolicy.MAX_REVERSE
    return (
        command.vx * longitudinal,
        command.vy * AmpPolicy.MAX_LATERAL,
        command.wz * AmpPolicy.MAX_YAW,
    )


def clock_time(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes}:{seconds:02}"


def separator() -> QFrame:
    line = QFrame()
    line.setObjectName("line")
    line.setFixedHeight(1)
    return line


class PortSelector(QComboBox):
    def wheelEvent(self, event) -> None:
        # Scrolling the sidebar must never select a device and trigger pkexec.
        event.ignore()


class MainWindow(QMainWindow):
    def __init__(self, simulation: Simulation):
        super().__init__()
        self.sim = simulation
        self.setWindowTitle(f"hunter_sim · {simulation.assets.label}")
        if self.windowIcon().isNull():
            self.setWindowIcon(app_icon())
        self.setMinimumSize(860, 560)
        available = self.screen().availableSize()
        self.resize(QSize(1360, 820).boundedTo(available - QSize(32, 64)))
        self.paused = False
        self.pressed_keys = set()
        self.pressed_buttons = set()
        self.stop_pending = False
        self.keycaps = {}
        self.last_recovery = self.sim.recoveries
        self.recovered_until = 0.0
        self.render_error = False
        self.glove = GloveReceiver()
        self.glove_hands: dict[str, HandRetargeter] = {}
        self.radio = RadioReceiver()
        self.radio_command: RadioCommand | None = None
        self.radio_mode: int | None = None
        self.radio_notice = ""
        self.radio_auth: QProcess | None = None
        self.radio_start_pending = False
        self.rebocap = RebocapReceiver()
        self.rebocap_notice = ""
        self.calibrate_at: float | None = None
        self.loader: RobotLoader | None = None
        self.closing = False

        self.viewport = Viewport(simulation)
        self.viewport.follow_changed.connect(self.follow_changed)
        self.viewport.renderer_failed.connect(
            self.show_render_error, Qt.ConnectionType.QueuedConnection
        )

        root = QWidget(objectName="root")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(16, 12, 16, 14)
        layout.setSpacing(12)
        layout.addLayout(self.build_header())
        workspace = QHBoxLayout()
        workspace.setSpacing(12)
        workspace.addWidget(self.build_stage(), 3)
        self.sidebar = self.build_sidebar()
        workspace.addWidget(self.sidebar, 1)
        layout.addLayout(workspace, 1)
        self.setCentralWidget(root)

        app = QApplication.instance()
        app.installEventFilter(self)
        self.accumulated = 0.0
        self.last_tick = perf_counter()
        self.next_status = 0.0
        self.timer = QTimer(self, timerType=Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.timer.start(16)
        QTimer.singleShot(1000, self.check_renderer)
        self.viewport.setFocus()
        self.configure_control_modes()

    def build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        header.setSpacing(9)
        mark = QLabel(objectName="brandMark")
        mark.setFixedSize(42, 42)
        mark.setPixmap(self.windowIcon().pixmap(mark.size(), 2))
        header.addWidget(mark)

        identity = QVBoxLayout()
        identity.setSpacing(0)
        identity.addWidget(label("hunter_sim", "brand"))
        self.model_info = label("", "small")
        self.update_model_info()
        identity.addWidget(self.model_info)
        header.addLayout(identity)
        header.addSpacing(14)

        selector_label = label("机器人型号", "small")
        header.addWidget(selector_label)
        self.robot_selector = QComboBox()
        self.robot_selector.setMinimumHeight(36)
        selector_label.setBuddy(self.robot_selector)
        self.robot_selector.setAccessibleName("机器人型号")
        for robot, title in ROBOT_LABELS.items():
            self.robot_selector.addItem(title, robot)
        self.robot_selector.setCurrentIndex(
            self.robot_selector.findData(self.sim.assets.robot)
        )
        self.robot_selector.currentIndexChanged.connect(self.change_robot)
        header.addWidget(self.robot_selector)
        header.addStretch()

        self.pause_icon = icon("pause", "#ffffff")
        self.resume_icon = icon("play", "#ffffff")
        self.pause_button = QPushButton(
            self.pause_icon, "暂停", objectName="pause", clicked=self.toggle_pause
        )
        self.pause_button.setToolTip("空格键 · 暂停或继续仿真")
        header.addWidget(self.pause_button)
        self.reset_button = QPushButton(icon("reset"), "重置", clicked=self.reset_scene)
        self.reset_button.setToolTip("R · 恢复起点、站姿与相机")
        header.addWidget(self.reset_button)
        self.fullscreen_button = QPushButton(
            icon("fullscreen"), "全屏", clicked=self.toggle_fullscreen
        )
        self.fullscreen_button.setToolTip("F11 · 切换全屏")
        header.addWidget(self.fullscreen_button)
        return header

    def build_stage(self) -> QFrame:
        card = QFrame(objectName="stage")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(0)

        header = QHBoxLayout()
        header.setContentsMargins(15, 10, 11, 10)
        header.setSpacing(12)
        header.addWidget(label("仿真视窗", "stageTitle"))
        self.scene_mode = QLabel(objectName="sceneMode")
        header.addWidget(self.scene_mode)
        header.addStretch()
        self.follow_button = QPushButton(
            icon("follow", "#c7d4e1"), "跟随相机", objectName="follow", checkable=True
        )
        self.follow_button.setChecked(True)
        self.follow_button.toggled.connect(self.viewport.set_following)
        self.follow_button.setToolTip("跟随机器人在场地移动")
        header.addWidget(self.follow_button)
        self.view_reset = QPushButton(
            icon("target", "#c7d4e1"),
            "复位视角",
            objectName="viewReset",
            clicked=self.viewport.reset_camera,
        )
        header.addWidget(self.view_reset)
        layout.addLayout(header)
        self.scene_stack = QStackedWidget()
        self.scene_stack.addWidget(self.viewport)
        self.load_notice = label("", "stageTitle")
        self.load_notice.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scene_stack.addWidget(self.load_notice)
        layout.addWidget(self.scene_stack, 1)

        layout.addLayout(self.build_telemetry())
        return card

    def build_sidebar(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(304)
        panel.setMaximumWidth(380)
        column = QVBoxLayout(panel)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        sidebar = QWidget(objectName="sidebar")
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(0, 0, 5, 0)
        layout.setSpacing(10)
        self.mode_tabs = QTabBar(
            objectName="controlModes", expanding=True, drawBase=False
        )
        self.mode_tabs.setAccessibleName("机器人控制模式")
        self.keyboard_tab = self.mode_tabs.addTab("键盘行走")
        self.radio_tab = self.mode_tabs.addTab("遥控器")
        self.mocap_tab = self.mode_tabs.addTab("Rebocap 动捕")
        self.dance_tab = self.mode_tabs.addTab("动作库")
        column.addWidget(self.mode_tabs)
        self.movement_card = self.build_movement()
        self.radio_card = self.build_radio()
        self.mocap_card = self.build_mocap()
        self.dance_card = self.build_dances()
        layout.addWidget(self.movement_card)
        layout.addWidget(self.radio_card)
        layout.addWidget(self.mocap_card)
        layout.addWidget(self.dance_card)
        self.mode_tabs.currentChanged.connect(self.change_control_mode)
        self.glove_card = self.build_glove()
        layout.addWidget(self.glove_card)
        layout.addWidget(self.build_mouse_guide())
        layout.addStretch()

        scroll = QScrollArea(widgetResizable=True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(sidebar)
        column.addWidget(scroll, 1)
        return panel

    def section(self, title: str, glyph: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setProperty("role", "card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 10, 14, 11)
        layout.setSpacing(6)
        heading = QHBoxLayout()
        heading.setSpacing(8)
        section_icon = QLabel()
        section_icon.setPixmap(icon(glyph, "#ac471e").pixmap(QSize(18, 18), 2))
        heading.addWidget(section_icon)
        heading.addWidget(label(title, "section"))
        heading.addStretch()
        layout.addLayout(heading)
        return card, layout

    def build_movement(self) -> QFrame:
        card, layout = self.section("方向控制", "keyboard")
        keys = QGridLayout()
        keys.setSpacing(7)
        for index, (key, shortcut, name, arrow) in enumerate(DIRECTIONS):
            button = QPushButton(objectName="keycap")
            button.setAccessibleName(f"{name} ({shortcut})")
            button.setFixedHeight(58)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            face = QVBoxLayout(button)
            face.setContentsMargins(10, 4, 10, 5)
            face.setSpacing(0)
            top = QHBoxLayout()
            top.addWidget(label(shortcut, "keyLetter"))
            top.addStretch()
            top.addWidget(label(arrow, "keyArrow"))
            face.addLayout(top)
            face.addWidget(label(name, "keyAction"))
            for child in button.findChildren(QLabel):
                child.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            button.pressed.connect(
                lambda direction=key: self.set_button(direction, True)
            )
            button.released.connect(
                lambda direction=key: self.set_button(direction, False)
            )
            self.keycaps[key] = button
            keys.addWidget(button, index // 3, index % 3)
        layout.addLayout(keys)
        layout.addWidget(label("按住按键或按钮移动，也可使用方向键。", "small"))
        layout.addWidget(separator())

        layout.addWidget(label("命令速度", "section"))
        commands = QGridLayout()
        commands.setHorizontalSpacing(6)
        commands.setVerticalSpacing(2)
        self.command_values = []
        for col, (title, axis) in enumerate(
            (("前后 m/s", "vx"), ("横移 m/s", "vy"), ("转向 rad/s", "wz"))
        ):
            value = label("0.00", "mono")
            value.setAccessibleName(f"{axis} {title} 命令速度")
            self.command_values.append(value)
            commands.addWidget(label(title, "small"), 0, col)
            commands.addWidget(value, 1, col)
            commands.setColumnStretch(col, 1)
        layout.addLayout(commands)
        layout.addWidget(separator())

        row = QHBoxLayout()
        row.addWidget(label("急停", "section"))
        row.addStretch()
        for pair in ("W + S", "A + D", "Q + E"):
            row.addWidget(label(pair, "mouseKey"))
        layout.addLayout(row)
        layout.addWidget(label("同时按住任意一组，停止移动和转向。", "small"))
        return card

    def build_mocap(self) -> QFrame:
        card, layout = self.section("VMC 接收", "target")
        self.rebocap_status = QLabel(objectName="captureStatus", wordWrap=True)
        self.rebocap_status.setAccessibleName("动捕接收状态")
        layout.addWidget(self.rebocap_status)

        port_line = QHBoxLayout()
        port_line.addWidget(label("VMC 端口"))
        port_line.addStretch()
        self.rebocap_port = QSpinBox(minimum=1, maximum=65535, value=DEFAULT_PORT)
        self.rebocap_port.setMinimumHeight(34)
        self.rebocap_port.setAccessibleName("VMC 接收端口")
        port_line.addWidget(self.rebocap_port)
        layout.addLayout(port_line)
        self.rebocap_lan = QCheckBox("接收局域网数据")
        self.rebocap_lan.setToolTip("Rebocap 与仿真运行在不同电脑时启用")
        layout.addWidget(self.rebocap_lan)

        self.rebocap_button = QPushButton(clicked=self.toggle_rebocap)
        layout.addWidget(self.rebocap_button)
        layout.addWidget(separator())
        self.mocap_button = QPushButton(
            objectName="captureAction", clicked=self.toggle_mocap
        )
        layout.addWidget(self.mocap_button)
        hint = label(
            "在 Rebocap 中完成动作校准并打开 VMC。点击校准后自然站立，双手放在身侧。",
            "small",
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        return card

    def build_glove(self) -> QFrame:
        card, layout = self.section("灵巧手遥操", "target")
        self.glove_status = QLabel(
            "接收已关闭", objectName="captureStatus", wordWrap=True
        )
        layout.addWidget(self.glove_status)
        row = QHBoxLayout()
        self.glove_protocol = QComboBox()
        self.glove_protocol.addItems(["TCP", "UDP"])
        self.glove_protocol.setAccessibleName("手套传输协议")
        row.addWidget(self.glove_protocol)
        row.addWidget(label("端口"))
        self.glove_port = QSpinBox(minimum=1, maximum=65535, value=GLOVE_PORT)
        self.glove_port.setAccessibleName("手套接收端口")
        row.addWidget(self.glove_port)
        layout.addLayout(row)
        self.glove_lan = QCheckBox("接收局域网手套数据")
        layout.addWidget(self.glove_lan)
        self.glove_button = QPushButton("开始接收手套", clicked=self.toggle_glove)
        layout.addWidget(self.glove_button)
        hint = label("在 ec-glove-tool stream 中启用对应手的 MediaPipe 输出。", "small")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        return card

    def stop_glove(self, status="接收已关闭") -> None:
        self.glove.close()
        self.glove_hands.clear()
        self.glove_status.setText(status)
        self.glove_button.setText("开始接收手套")
        for widget in (self.glove_protocol, self.glove_port, self.glove_lan):
            widget.setEnabled(True)

    def toggle_glove(self) -> None:
        if self.glove.server is not None:
            self.stop_glove()
            return
        if not self.glove_available:
            return
        try:
            self.glove.listen(
                self.glove_protocol.currentText(),
                self.glove_port.value(),
                self.glove_lan.isChecked(),
            )
        except OSError as error:
            self.stop_glove(f"监听失败 · {error}")
            return
        self.glove_status.setText("等待手套数据")
        self.glove_button.setText("停止接收手套")
        for widget in (self.glove_protocol, self.glove_port, self.glove_lan):
            widget.setEnabled(False)

    def poll_glove(self, now: float) -> None:
        if self.glove.server is None or not self.glove_available:
            return
        try:
            doc = self.glove.poll(now)
        except OSError as error:
            self.stop_glove(f"手套接收中断 · {error}")
            return
        if doc is None:
            if self.glove.last_packet is None:
                self.glove_status.setText("等待手套数据")
            elif now - self.glove.last_packet > 1.5:
                self.glove_status.setText("手套数据中断 · 保持手势")
            return
        status = []
        for side, label in (("left", "左手"), ("right", "右手")):
            hand = doc.get(side)
            directions = glove_directions(hand)
            if directions is not None:
                if not self.paused:
                    if side not in self.glove_hands:
                        self.glove_hands[side] = HandRetargeter(self.sim.model, side)
                    self.sim.set_hand_targets(
                        self.glove_hands[side].targets(directions)
                    )
                state = "暂停" if self.paused else "跟随中"
            elif isinstance(hand, dict) and hand.get("connected") is True:
                state = "等待有效骨架"
            else:
                state = "离线"
            status.append(f"{label}{state}")
        self.glove_status.setText(" · ".join(status))

    def build_radio(self) -> QFrame:
        card, layout = self.section("iBUS 接收机", "radio")
        self.radio_status = QLabel(
            "接收已关闭", objectName="captureStatus", wordWrap=True
        )
        self.radio_status.setAccessibleName("遥控器接收状态")
        layout.addWidget(self.radio_status)

        controls = QGridLayout()
        controls.setSpacing(7)
        controls.setColumnStretch(1, 1)
        self.radio_port = PortSelector()
        self.radio_port.setAccessibleName("遥控器串口")
        self.radio_port.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.radio_port.activated.connect(self.select_radio_port)
        self.radio_refresh = QPushButton("刷新", clicked=self.refresh_radio_ports)
        self.radio_refresh.setToolTip("重新扫描 /dev/ttyUSB 设备")
        controls.addWidget(label("接收机"), 0, 0)
        controls.addWidget(self.radio_port, 0, 1)
        controls.addWidget(self.radio_refresh, 0, 2)

        self.radio_baud = QComboBox()
        self.radio_baud.setAccessibleName("遥控器串口波特率")
        for baud in BAUD_RATES:
            self.radio_baud.addItem(str(baud), baud)
        self.radio_baud.setCurrentIndex(self.radio_baud.findData(DEFAULT_BAUD))
        self.radio_button = QPushButton("开始接收", clicked=self.toggle_radio)
        controls.addWidget(label("波特率"), 1, 0)
        controls.addWidget(self.radio_baud, 1, 1)
        controls.addWidget(self.radio_button, 1, 2)
        layout.addLayout(controls)
        layout.addWidget(separator())

        chips = QHBoxLayout()
        chips.setSpacing(4)
        self.radio_chips = {}
        for mode, channel in MODE_CHANNELS.items():
            chip = label(f"{channel} {MODE_LABELS[mode]}", "modeChip")
            chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
            chip.setAccessibleName(f"{channel} 模式指示")
            self.radio_chips[mode] = chip
            chips.addWidget(chip, 1)
        layout.addLayout(chips)
        self.radio_readout = label("", "radioValues")
        self.radio_readout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.radio_readout.setAccessibleName("遥控器速度指令")
        layout.addWidget(self.radio_readout)
        for channel, limits in (
            (
                "CH2 前后",
                f"−{AmpPolicy.MAX_REVERSE:g} ～ +{AmpPolicy.MAX_FORWARD:g} m/s",
            ),
            ("CH3 横移", f"±{AmpPolicy.MAX_LATERAL:g} m/s"),
            ("CH0 转向", f"±{AmpPolicy.MAX_YAW:g} rad/s"),
        ):
            row = QHBoxLayout()
            row.addWidget(label(channel, "small"))
            row.addStretch()
            row.addWidget(label(limits, "small"))
            layout.addLayout(row)
        layout.addWidget(
            label("拨到 CH5 后使用摇杆行走。\n切换控制标签会停止接收。", "small")
        )
        self.refresh_radio_ports()
        return card

    def refresh_radio_ports(self) -> None:
        ports = serial_ports()
        self.radio_port.clear()
        self.radio_port.addItems(ports)
        self.radio_port.setPlaceholderText("选择串口" if ports else "未检测到设备")
        self.radio_port.setCurrentIndex(-1)
        self.radio_notice = ""
        self.update_radio_status()

    def select_radio_port(self) -> None:
        port = self.radio_port.currentText()
        self.radio_notice = ""
        if not is_usb_port(port):
            self.stop_radio("设备已断开，请刷新串口")
        elif not os.access(port, os.R_OK | os.W_OK):
            self.request_radio_access(port, start=False)
        else:
            self.update_radio_status()

    def request_radio_access(self, port: str, *, start: bool) -> None:
        try:
            args = permission_args(port)
        except ValueError as error:
            self.stop_radio(str(error))
            return
        if not os.path.isfile("/usr/bin/setfacl"):
            self.stop_radio("缺少 setfacl，请安装 acl 软件包")
            return

        process = QProcess(self)
        self.radio_auth = process
        self.radio_start_pending = start
        self.update_radio_status()

        def finish(code: int) -> None:
            if self.radio_auth is not process:
                return
            self.radio_auth = None
            resume = self.radio_start_pending
            self.radio_start_pending = False
            process.deleteLater()
            if code == 126:
                self.stop_radio("已取消授权，可重新选择串口")
            elif code == -1:
                self.stop_radio("无法启动系统授权，请检查 pkexec")
            elif not is_usb_port(port) or self.radio_port.currentText() != port:
                self.stop_radio("设备已断开，请刷新串口")
            elif code or not os.access(port, os.R_OK | os.W_OK):
                self.stop_radio("授权失败，请检查系统认证服务和串口权限")
            elif resume:
                self.start_radio(port, retry=True)
            else:
                self.radio_notice = ""
                self.update_radio_status()

        def handle_error(error: QProcess.ProcessError) -> None:
            if error == QProcess.ProcessError.FailedToStart:
                finish(-1)

        process.finished.connect(finish)
        process.errorOccurred.connect(handle_error)
        process.start("/usr/bin/pkexec", args)

    def stop_radio(self, notice="") -> None:
        self.radio.close()
        self.radio_command = None
        self.radio_notice = notice
        if self.radio_mode is not None:
            self.radio_mode = None
            if self.radio_selected:
                self.sync_control_cards()
        self.update_radio_status()

    def toggle_radio(self) -> None:
        if self.radio_auth is not None:
            return
        if self.radio.listening:
            self.stop_radio()
            self.update_status()
        else:
            self.start_radio(self.radio_port.currentText())

    def start_radio(self, port: str, *, retry: bool = False) -> None:
        if not self.radio_selected:
            return
        if not is_usb_port(port):
            self.stop_radio("设备不可用，请刷新后重新选择")
            return
        try:
            self.radio.listen(port, self.radio_baud.currentData())
        except PermissionError:
            if retry:
                self.stop_radio("仍无法访问串口，请检查设备权限")
            else:
                self.request_radio_access(port, start=True)
            return
        except (OSError, ValueError) as error:
            self.stop_radio(f"打开串口失败 · {error}")
            return
        self.radio_notice = ""
        self.update_status()
        self.viewport.setFocus()

    def poll_radio(self, now: float) -> None:
        if not self.radio_selected or not self.radio.listening:
            return
        try:
            command = self.radio.poll(now)
        except OSError as error:
            self.stop_radio(f"遥控器接收中断 · {error}")
            return
        self.radio_command = command
        if command is not None:
            self.apply_radio_mode(command.mode)

    def apply_radio_mode(self, mode: int) -> None:
        """Follow the transmitter switch, as controller_switcher_node does."""
        if not self.radio_selected or mode == self.radio_mode:
            return
        self.radio_mode = mode
        self.sync_control_cards()
        # CH6 plays the selected take once.  Flip back to CH5 and again to replay.
        if (
            mode == 4
            and self.sim.dance is None
            and self.dance_selector.currentIndex() >= 0
        ):
            self.toggle_dance()

    def update_radio_status(self) -> None:
        command = self.radio_command
        for mode, chip in self.radio_chips.items():
            self.set_style_property(
                chip, "active", command is not None and command.mode == mode
            )
        if command is None:
            self.radio_readout.setText("vx  —  ·  vy  —  ·  wz  —")
        else:
            vx, vy, wz = radio_velocity(command)
            self.radio_readout.setText(f"vx {vx:+.2f} · vy {vy:+.2f} · wz {wz:+.2f}")
        authorizing = self.radio_auth is not None
        editable = not self.radio.listening and not authorizing
        self.radio_refresh.setEnabled(editable)
        self.radio_port.setEnabled(editable and self.radio_port.count() > 0)
        self.radio_baud.setEnabled(editable)
        self.radio_button.setEnabled(
            not authorizing and self.radio_port.currentIndex() >= 0
        )
        self.radio_button.setText("停止接收" if self.radio.listening else "开始接收")
        if authorizing:
            status = "请在系统窗口中授权访问串口"
        elif self.radio_notice:
            status = self.radio_notice
        elif not self.radio_port.count():
            status = "插入 USB 接收机后点击刷新"
        elif self.radio_port.currentIndex() < 0:
            status = "请选择 /dev/ttyUSB 串口"
        elif not self.radio.listening:
            status = "串口已就绪"
        elif command is not None:
            status = f"已连接 · {MODE_LABELS[command.mode]}"
        elif self.radio.last_frame:
            status = "遥控器信号中断"
        else:
            status = "等待遥控器数据"
        self.radio_status.setText(status)
        self.set_style_property(self.radio_status, "active", command is not None)
        self.set_style_property(
            self.radio_status,
            "warning",
            bool(self.radio_notice)
            or (
                self.radio.listening and command is None and bool(self.radio.last_frame)
            ),
        )

    def build_dances(self) -> QFrame:
        card, layout = self.section("Mimic · 选择动作", "play")
        self.dance_selector = QComboBox()
        self.dance_selector.setAccessibleName("选择动作")
        layout.addWidget(self.dance_selector)
        self.dance_method = label("", "small")
        layout.addWidget(self.dance_method)
        self.tracking_method = QComboBox()
        self.tracking_method.setAccessibleName("动作对照方式")
        self.tracking_method.addItems(["SuperMimic 策略跟踪", "参考姿态回放"])
        layout.addWidget(self.tracking_method)
        self.dance_meter = QProgressBar()
        self.dance_meter.setAccessibleName("动作播放进度")
        self.dance_meter.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.dance_meter)
        self.dance_button = QPushButton(
            "播放", objectName="captureAction", clicked=self.toggle_dance
        )
        layout.addWidget(self.dance_button)
        self.dance_selector.currentIndexChanged.connect(self.select_dance)
        self.refresh_dances()
        return card

    def refresh_dances(self) -> None:
        previous = self.dance_selector.currentText()
        self.dance_choices = available_dances(self.sim.assets.body_robot)
        with QSignalBlocker(self.dance_selector):
            self.dance_selector.clear()
            self.dance_selector.addItems([dance.title for dance in self.dance_choices])
            self.dance_selector.setCurrentIndex(
                max(0, self.dance_selector.findText(previous))
            )
        self.select_dance(self.dance_selector.currentIndex())

    def select_dance(self, index: int) -> None:
        self.dance_button.setEnabled(index >= 0)
        if index < 0:
            self.tracking_method.hide()
            self.dance_method.setText("暂无该型号的参考动作")
            self.dance_method.show()
            self.set_dance_time(0)
            return
        dance = self.dance_choices[index]
        self.tracking_method.setVisible(dance.compare)
        self.dance_method.setVisible(not dance.compare)
        self.dance_method.setText(
            "动捕轨迹回放" if dance.replay else "SuperMimic 策略跟踪"
        )
        self.dance_meter.setRange(0, round(dance.duration * 100))
        self.set_dance_time(0)

    def set_dance_time(self, elapsed: float) -> None:
        index = self.dance_selector.currentIndex()
        duration = self.dance_choices[index].duration if index >= 0 else 0.0
        self.dance_meter.setValue(round(elapsed * 100))

        self.dance_meter.setFormat(f"{clock_time(elapsed)} / {clock_time(duration)}")

    def stop_dance(self) -> None:
        if self.sim.dance:
            self.sim.stop_dance()
            # Stopping a reference replay resets the pose, even while paused.
            self.viewport.sync_pose()

    def toggle_dance(self) -> None:
        if self.sim.dance:
            self.stop_dance()
        else:
            try:
                dance = self.dance_choices[self.dance_selector.currentIndex()]
                if dance.compare and self.tracking_method.currentIndex() == 1:
                    dance = replace(dance, replay=True)
                self.sim.start_dance(dance)
            except (OSError, KeyError, ValueError) as error:
                QMessageBox.warning(self, "无法播放动作", str(error))
                return
            self.viewport.cancel_drag()
            self.set_paused(False)
        self.update_status()

    def build_mouse_guide(self) -> QFrame:
        card, layout = self.section("视窗操作", "mouse")
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        for i, (key, action) in enumerate(
            (
                ("左键", "旋转视角"),
                ("中键", "平移视角"),
                ("右键", "拖拽施力"),
                ("滚轮", "缩放"),
            )
        ):
            col = (i % 2) * 2
            key_label = label(key, "mouseKey")
            action_label = label(action, "small")
            grid.addWidget(key_label, i // 2, col)
            grid.addWidget(action_label, i // 2, col + 1)
            grid.setColumnStretch(col + 1, 1)
        layout.addLayout(grid)
        return card

    def build_telemetry(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 10, 0, 10)
        row.setSpacing(0)
        self.force_text = label("", "reading")
        self.peak_text = label("", "reading")
        self.x_text = label("", "reading")
        self.y_text = label("", "reading")
        for title, value in (
            ("当前外力", self.force_text),
            ("拉拽峰值", self.peak_text),
            ("X 坐标", self.x_text),
            ("Y 坐标", self.y_text),
        ):
            if row.count():
                rule = QFrame(objectName="metricRule")
                rule.setFixedWidth(1)
                row.addWidget(rule)
            content = QVBoxLayout()
            content.setContentsMargins(14, 2, 8, 2)
            content.setSpacing(2)
            heading = QHBoxLayout()
            heading.addWidget(label(title, "metricTitle"))
            if value is self.force_text:
                self.force_meter = QProgressBar(
                    textVisible=False, objectName="forceMeter"
                )
                self.force_meter.setRange(0, round(MAX_PULL_FORCE))
                self.force_meter.setFixedSize(36, 5)
                self.force_meter.setAccessibleName("外力占上限的比例")
                self.force_meter.setToolTip(f"水平拉力上限 {MAX_PULL_FORCE:g} N")
                heading.addWidget(self.force_meter)
            heading.addStretch()
            content.addLayout(heading)
            value.setAccessibleName(title)
            content.addWidget(value)
            row.addLayout(content, 1)
        return row

    def update_model_info(self) -> None:
        self.model_info.setText(
            f"MuJoCo · {self.sim.model.nu} 个关节 · {1 / POLICY_DT:g} Hz"
        )

    def change_robot(self, index: int) -> None:
        assets = DeployAssets(self.sim.assets.root, self.robot_selector.itemData(index))
        self.load_notice.setText(f"正在加载 {assets.label}…")
        if self.loader:
            if self.loader.assets != assets:
                self.loader.cancel()
            return
        if assets == self.sim.assets:
            return
        cached = self.viewport.cached
        if cached and cached[0].assets == assets:
            self.viewport.cached = None
            simulation, renderer = cached
            simulation.reset()
            simulation.recoveries = 0
            self.activate_robot(simulation, renderer)
            return
        self.viewport.evict_cached()
        self.viewport.cancel_drag()
        self.clear_input()
        self.timer.stop()
        self.scene_stack.setCurrentWidget(self.load_notice)
        self.set_sim_controls_enabled(False)
        self.scene_mode.setText("●  切换型号中")
        self.loader = RobotLoader(assets, self.viewport)
        self.loader.finished.connect(self.robot_loaded)
        self.loader.start()

    def set_sim_controls_enabled(self, enabled: bool) -> None:
        for widget in (
            self.sidebar,
            self.reset_button,
            self.pause_button,
            self.follow_button,
            self.view_reset,
        ):
            widget.setEnabled(enabled)

    def robot_loaded(self) -> None:
        loader = self.loader
        self.loader = None
        loader.deleteLater()
        if loader.surface:
            loader.surface.deleteLater()
        assets = loader.assets
        wanted = self.robot_selector.currentData()
        error_message = loader.error
        if self.closing or loader.cancelled:
            self.viewport.discard_context(loader.renderer)
            loader.renderer = loader.simulation = None
            if self.closing:
                self.close()
                return
            if wanted != self.sim.assets.robot:
                self.change_robot(self.robot_selector.currentIndex())
                return
            error_message = ""
        elif not error_message:
            try:
                self.activate_robot(loader.simulation, loader.renderer)
            except Exception as error:
                LOGGER.exception("切换到 %s 失败", assets.label)
                self.viewport.discard_context(loader.renderer)
                error_message = str(error) or type(error).__name__
        if error_message:
            with QSignalBlocker(self.robot_selector):
                self.robot_selector.setCurrentIndex(
                    self.robot_selector.findData(self.sim.assets.robot)
                )
        self.scene_stack.setCurrentWidget(self.viewport)
        self.set_sim_controls_enabled(True)
        self.update_status()
        self.viewport.setFocus()
        self.last_tick = perf_counter()
        self.accumulated = 0.0
        self.timer.start()
        if error_message:
            QMessageBox.critical(self, f"无法加载 {assets.label}", error_message)

    def activate_robot(self, simulation: Simulation, renderer) -> None:
        self.viewport.set_simulation(simulation, renderer)
        self.sim = simulation
        self.refresh_dances()
        self.last_recovery = simulation.recoveries
        self.recovered_until = 0.0
        self.calibrate_at = None
        self.rebocap.close()
        self.rebocap_notice = ""
        self.configure_control_modes()
        self.set_paused(False)
        self.setWindowTitle(f"hunter_sim · {simulation.assets.label}")
        self.update_model_info()
        self.last_tick = perf_counter()
        self.viewport.setFocus()

    def configure_control_modes(self) -> None:
        with QSignalBlocker(self.mode_tabs):
            self.mode_tabs.setCurrentIndex(self.keyboard_tab)
        self.change_control_mode()

    @property
    def radio_selected(self) -> bool:
        return self.mode_tabs.currentIndex() == self.radio_tab

    @property
    def mocap_selected(self) -> bool:
        return self.mode_tabs.currentIndex() == self.mocap_tab or (
            self.radio_selected and self.radio_mode == 5
        )

    @property
    def glove_available(self) -> bool:
        return self.mocap_selected and bool(self.sim.hand_actuators)

    @property
    def dance_selected(self) -> bool:
        return self.mode_tabs.currentIndex() == self.dance_tab or (
            self.radio_selected and self.radio_mode == 4
        )

    @property
    def radio_driving(self) -> bool:
        return (
            self.radio_selected
            and not self.paused
            and self.sim.mocap_return is None
            and self.radio_command is not None
            and self.radio_command.mode == 3
        )

    @property
    def keyboard_enabled(self) -> bool:
        return self.mode_tabs.currentIndex() == self.keyboard_tab and not (
            self.paused or self.sim.mocap_return
        )

    def change_control_mode(self) -> None:
        if not self.radio_selected:
            # An in-flight permission request must not restart a hidden receiver.
            self.radio_start_pending = False
            if self.radio.listening:
                self.stop_radio()
        self.sync_control_cards()

    def sync_control_cards(self) -> None:
        """Keep CH6/CH7 controls below the receiver without changing the tab."""
        self.clear_input()
        self.calibrate_at = None
        self.stop_dance()
        self.sim.stop_mocap()
        self.rebocap.close()
        self.rebocap_notice = ""
        self.movement_card.setVisible(
            self.mode_tabs.currentIndex() == self.keyboard_tab
        )
        self.radio_card.setVisible(self.radio_selected)
        self.mocap_card.setVisible(self.mocap_selected)
        self.glove_card.setVisible(self.glove_available)
        if not self.glove_available:
            self.stop_glove()
            self.sim.reset_hand_targets()
        self.dance_card.setVisible(self.dance_selected)
        self.set_dance_time(0)
        self.update_status()

    def toggle_rebocap(self) -> None:
        self.calibrate_at = None
        self.rebocap_notice = ""
        self.rebocap_status.setToolTip("")
        if self.rebocap.listening:
            self.sim.stop_mocap()
            self.rebocap.close()
        else:
            try:
                self.rebocap.listen(
                    self.rebocap_port.value(), lan=self.rebocap_lan.isChecked()
                )
            except OSError as error:
                self.rebocap_notice = "无法绑定 UDP 端口，请更换端口"
                self.rebocap_status.setToolTip(str(error))
        self.update_status()

    def toggle_mocap(self) -> None:
        if self.sim.mocap is not None:
            self.sim.stop_mocap()
        elif self.calibrate_at is not None:
            self.calibrate_at = None
        elif self.sim.mocap_return is None:
            now = perf_counter()
            if self.rebocap.frame(now) is not None:
                self.rebocap_notice = ""
                self.calibrate_at = now + 3.0
                self.viewport.cancel_drag()
                self.set_paused(False)
        self.update_status()

    def toggle_pause(self) -> None:
        self.set_paused(not self.paused)

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        self.accumulated = 0.0
        self.last_tick = perf_counter()
        self.viewport.sync_pose()
        self.clear_input()
        if paused:
            self.calibrate_at = None
            self.viewport.cancel_drag()
            if self.sim.mocap is not None:
                self.sim.mocap.clear_buffer()
        self.pause_button.setText("继续" if paused else "暂停")
        self.pause_button.setIcon(self.resume_icon if paused else self.pause_icon)
        self.set_style_property(self.scene_mode, "paused", paused)
        self.update_status()

    def reset_scene(self) -> None:
        self.stop_glove()
        self.viewport.cancel_drag()
        self.sim.reset()
        self.set_dance_time(0)
        self.rebocap_notice = ""
        self.calibrate_at = None
        self.recovered_until = 0.0
        self.set_paused(False)
        self.viewport.set_following(True)
        self.viewport.reset_camera()

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def follow_changed(self, following: bool) -> None:
        self.follow_button.setChecked(following)

    def set_button(self, key: Key, pressed: bool) -> None:
        if pressed:
            self.pressed_buttons.add(key)
        else:
            self.pressed_buttons.discard(key)
        self.update_movement_keys()

    def clear_input(self) -> None:
        self.pressed_keys.clear()
        self.pressed_buttons.clear()
        self.stop_pending = False
        for button in self.keycaps.values():
            button.setDown(False)
        self.update_movement_keys()

    @staticmethod
    def set_style_property(widget: QWidget, name: str, value: bool) -> None:
        if widget.property(name) != value:
            widget.setProperty(name, value)
            widget.style().unpolish(widget)
            widget.style().polish(widget)
            widget.update()

    def active_keys(self) -> set:
        return {
            ARROW_KEYS.get(key, key) for key in self.pressed_keys
        } | self.pressed_buttons

    @staticmethod
    def opposing_keys(keys: set) -> bool:
        return any(pair <= keys for pair in OPPOSITE_KEYS)

    def update_movement_keys(self) -> None:
        active = self.active_keys()
        # Keep even a short overlap between two 50 Hz control ticks.
        if self.opposing_keys(active):
            self.stop_pending = True
        for direction, button in self.keycaps.items():
            self.set_style_property(button, "active", direction in active)

    def requested_velocity(self) -> np.ndarray:
        if self.radio_driving:
            return np.array(radio_velocity(self.radio_command))
        if not self.keyboard_enabled:
            return np.zeros(3)
        keys = self.active_keys()
        if self.opposing_keys(keys):
            return np.zeros(3)
        x = int(Key.Key_W in keys) - int(Key.Key_S in keys)
        y = int(Key.Key_A in keys) - int(Key.Key_D in keys)
        yaw = int(Key.Key_Q in keys) - int(Key.Key_E in keys)
        # Normalize movement before applying the asymmetric AMP speed limits.
        length = max(1.0, hypot(x, y))
        longitudinal = KEYBOARD_SPEED[0] if x > 0 else AmpPolicy.MAX_REVERSE
        return np.array(
            (
                x * longitudinal / length,
                y * KEYBOARD_SPEED[1] / length,
                yaw * KEYBOARD_SPEED[2],
            )
        )

    def eventFilter(self, watched, event) -> bool:
        event_type = event.type()
        if event_type not in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            return super().eventFilter(watched, event)
        if not isinstance(watched, QWidget) or watched.window() is not self:
            return False
        if watched in (
            self.robot_selector,
            self.dance_selector,
            self.tracking_method,
            self.radio_port,
            self.radio_baud,
            self.rebocap_port,
            self.glove_protocol,
            self.glove_port,
        ):
            return False
        key, down = event.key(), event_type == QEvent.Type.KeyPress
        if self.loader and key != Key.Key_F11:
            return False
        if event.modifiers() & (
            Qt.KeyboardModifier.ControlModifier
            | Qt.KeyboardModifier.AltModifier
            | Qt.KeyboardModifier.MetaModifier
        ):
            if not down and key in self.pressed_keys:
                self.pressed_keys.discard(key)
                self.update_movement_keys()
            return False
        if (
            self.mode_tabs.currentIndex() == self.keyboard_tab
            and key in MOVEMENT_KEYS
            and not (key in ARROW_KEYS and isinstance(watched, QTabBar))
        ):
            if not event.isAutoRepeat():
                if down and self.keyboard_enabled:
                    self.pressed_keys.add(key)
                elif not down:
                    self.pressed_keys.discard(key)
                self.update_movement_keys()
            return True
        if isinstance(watched, QCheckBox) and key == Key.Key_Space:
            return False
        shortcuts = {
            Key.Key_R: self.reset_scene,
            Key.Key_F11: self.toggle_fullscreen,
            Key.Key_Escape: self.escape,
            Key.Key_Space: self.toggle_pause,
        }
        if isinstance(watched, QPushButton):
            shortcuts[Key.Key_Return] = shortcuts[Key.Key_Enter] = watched.click
        if key in shortcuts:
            if down and not event.isAutoRepeat():
                shortcuts[key]()
            return True
        return False

    def escape(self) -> None:
        if self.viewport.dragging_robot:
            self.viewport.cancel_drag()
        elif self.calibrate_at is not None:
            self.calibrate_at = None
        elif self.sim.mocap is not None:
            self.sim.stop_mocap()
        elif self.sim.dance:
            self.stop_dance()
            self.update_status()
        elif self.isFullScreen():
            self.toggle_fullscreen()

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow():
            self.clear_input()
            self.viewport.cancel_drag()
        if event.type() == QEvent.Type.WindowStateChange:
            self.fullscreen_button.setText(
                "退出全屏" if self.isFullScreen() else "全屏"
            )
        super().changeEvent(event)

    def tick(self) -> None:
        now = perf_counter()
        elapsed = min(now - self.last_tick, 0.10)
        self.last_tick = now
        if (
            self.paused
            and not self.radio.listening
            and not self.rebocap.listening
            and self.glove.server is None
        ):
            return
        self.poll_radio(now)
        self.poll_glove(now)
        try:
            frame = self.rebocap.poll(now)
        except OSError as error:
            frame = None
            self.rebocap.close()
            self.rebocap_notice = "VMC 接收异常，请重新开始接收"
            self.rebocap_status.setToolTip(str(error))
        if frame is None and self.sim.mocap is not None:
            self.sim.stop_mocap()
            if self.rebocap.listening:
                self.rebocap_notice = "动捕信号中断"
        if self.calibrate_at is not None:
            if frame is None:
                self.calibrate_at = None
                if self.rebocap.listening:
                    self.rebocap_notice = "信号中断，校准已取消"
            elif now >= self.calibrate_at:
                self.calibrate_at = None
                self.sim.start_mocap(frame)
                self.set_paused(False)
        if not self.paused:
            if self.sim.mocap is not None and frame is not None:
                self.sim.mocap.capture(frame)
            self.accumulated += elapsed
            dance = self.sim.dance
            if self.accumulated >= POLICY_DT:
                command = self.requested_velocity()
                keyboard = self.keyboard_enabled
                held_stop = keyboard and self.opposing_keys(self.active_keys())
                while self.accumulated >= POLICY_DT:
                    self.accumulated -= POLICY_DT
                    self.viewport.capture_pose()
                    self.sim.step(
                        command,
                        frame,
                        now=now - self.accumulated,
                        keyboard=keyboard,
                        quick_stop=held_stop or (keyboard and self.stop_pending),
                    )
                    self.stop_pending = False
                if keyboard:
                    self.update_command_values()
            if (
                dance
                and self.sim.dance is None
                and dance.motion.index == len(dance.motion.position)
            ):
                self.set_dance_time(dance.dance.duration)
            if self.sim.recoveries != self.last_recovery:
                self.last_recovery = self.sim.recoveries
                self.recovered_until = now + 2.5
                if self.calibrate_at is not None:
                    self.calibrate_at = now + 3.0
                self.viewport.cancel_drag()
                self.clear_input()
                self.viewport.sync_pose()
            if not self.isMinimized():
                self.viewport.present(elapsed, self.accumulated / POLICY_DT)
        # Text and meters can refresh less often than input and 3D motion.
        if now >= self.next_status:
            self.update_status()
            self.next_status = now + 0.08

    def update_command_values(self) -> None:
        # Display the post-ramp command used by AMP, including quick stops.
        for label_widget, value in zip(
            self.command_values, self.sim.command, strict=True
        ):
            label_widget.setText(f"{value:+.2f}" if abs(value) >= 0.005 else "0.00")

    def update_status(self) -> None:
        dance = self.sim.dance
        self.viewport.pull_enabled = (
            not self.paused
            and self.calibrate_at is None
            and not (dance and dance.dance.replay)
        )
        self.tracking_method.setEnabled(dance is None)
        self.dance_selector.setEnabled(dance is None)
        self.dance_button.setText("停止" if dance else "播放")
        if dance:
            self.set_dance_time(dance.elapsed)
        tracking = self.sim.mocap
        dragging = self.viewport.dragging_robot
        if dragging:
            state = "受力中" if self.sim.pull_strength >= 1.0 else "已选中施力点"
        elif self.paused:
            state = "仿真已暂停"
        elif perf_counter() < self.recovered_until:
            state = "失稳后已复位"
        elif dance:
            state = dance.dance.title
            if dance.dance.compare:
                torso = self.sim.data.body("torso_link").xmat.reshape(3, 3)
                pitch = np.degrees(np.arctan2(-torso[2, 0], hypot(*torso[:2, 0])))
                state = f"躯干{'前倾' if pitch >= 0 else '后倾'} {abs(pitch):.1f}°"
        elif tracking:
            state = "动捕缓冲中" if tracking.buffering else "正在跟随 Rebocap"
        elif self.sim.mocap_return is not None:
            state = "返回站姿"
        elif self.mocap_selected:
            state = "动捕待命"
        elif self.dance_selected:
            state = "动作待命"
        elif self.radio_driving:
            command = self.radio_command
            steering = abs(command.vx) + abs(command.vy) + abs(command.wz) > 1e-3
            state = "遥控器行走" if steering else "遥控器待命"
        elif self.radio_selected:
            state = "遥控器待命"
        else:
            keys = self.active_keys()
            if self.opposing_keys(keys):
                state = "急停"
            else:
                state = "AMP 行走" if keys else "站立待命"
        self.scene_mode.setText(f"●  {state}")
        self.set_style_property(
            self.scene_mode,
            "active",
            bool(
                dragging
                or tracking
                or dance
                or self.active_keys()
                or (self.radio_driving and state == "遥控器行走")
            ),
        )

        for button in self.keycaps.values():
            button.setEnabled(self.keyboard_enabled)
        if self.radio_selected:
            self.update_radio_status()
        if self.mode_tabs.currentIndex() == self.keyboard_tab:
            self.update_command_values()
        self.force_text.setText(f"{self.sim.pull_strength:.0f} N")
        self.force_meter.setValue(round(self.sim.pull_strength))
        self.peak_text.setText(f"{self.sim.peak_pull_strength:.0f} N")
        self.set_style_property(
            self.force_text, "active", self.sim.pull_strength >= 1.0
        )
        self.x_text.setText(f"{self.sim.root[0]:+.2f} m")
        self.y_text.setText(f"{self.sim.root[1]:+.2f} m")
        if self.mocap_selected:
            self.update_mocap_status()

    def update_mocap_status(self) -> None:
        tracking = self.sim.mocap
        listening = self.rebocap.listening
        now = perf_counter()
        ready = self.rebocap.frame(now) is not None
        action = "校准并开始跟随"
        if tracking:
            if self.paused:
                status = "跟随已暂停"
            elif tracking.buffering:
                status = "正在缓冲动捕数据"
            else:
                status = f"正在跟随 · 延迟约 {tracking.delay:.1f} 秒"
            action = "停止跟随"
        elif self.calibrate_at is not None:
            count = max(1, ceil(self.calibrate_at - now))
            status = f"{count} 秒后校准 · 请保持自然站姿"
            action = "取消校准"
        elif ready:
            status = "已收到骨骼数据"
        elif self.rebocap_notice:
            status = self.rebocap_notice
        elif listening and self.rebocap.bones:
            status = "已收到 VMC · 等待完整骨骼"
        else:
            status = "等待 Rebocap 数据" if listening else "接收已关闭"
        self.rebocap_status.setText(status)
        self.set_style_property(self.rebocap_status, "active", ready)
        self.set_style_property(
            self.rebocap_status, "warning", status == self.rebocap_notice
        )
        self.rebocap_button.setText("停止接收" if listening else "开始接收")
        self.rebocap_port.setEnabled(not listening)
        self.rebocap_lan.setEnabled(not listening)
        self.mocap_button.setText(action)
        self.mocap_button.setEnabled(
            tracking is not None
            or self.calibrate_at is not None
            or (ready and self.sim.mocap_return is None)
        )

    def check_renderer(self) -> None:
        if self.isVisible() and not self.loader and not self.viewport.isValid():
            self.show_render_error("无法创建 OpenGL 上下文。请检查桌面会话和显卡驱动。")

    def show_render_error(self, detail: str) -> None:
        if not self.render_error:
            self.render_error = True
            self.timer.stop()
            QMessageBox.critical(self, "无法显示 MuJoCo 场景", detail)
            self.close()

    def closeEvent(self, event) -> None:
        if self.loader:
            self.closing = True
            self.loader.cancel()
            self.robot_selector.setEnabled(False)
            self.load_notice.setText("正在关闭仿真…")
            event.ignore()
            return
        self.timer.stop()
        self.rebocap.close()
        self.glove.close()
        if self.radio_auth is not None:
            process, self.radio_auth = self.radio_auth, None
            process.kill()
            process.waitForFinished(1000)
        self.radio.close()
        QApplication.instance().removeEventFilter(self)
        self.viewport.release_gl()
        super().closeEvent(event)
