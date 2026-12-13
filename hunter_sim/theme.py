"""Colors, typography and small line icons for the desktop controls."""

from PySide6.QtCore import QPointF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF

from .assets import PROJECT_ROOT

ICONS = {
    "mouse": (
        (
            (7, 3),
            (13, 3),
            (16, 6),
            (16, 13),
            (14, 16),
            (11, 18),
            (9, 18),
            (6, 16),
            (4, 13),
            (4, 6),
            (7, 3),
        ),
        ((10, 3), (10, 8)),
    ),
    "pause": (((7, 4), (7, 16)), ((13, 4), (13, 16))),
    "play": (((7, 4), (16, 10), (7, 16), (7, 4)),),
    "reset": (
        ((4, 8), (4, 3)),
        ((4, 8), (9, 8)),
        ((4, 8), (7, 5), (11, 4), (15, 6), (17, 10), (15, 14), (11, 16), (7, 15)),
    ),
    "fullscreen": (
        ((3, 7), (3, 3), (7, 3)),
        ((13, 3), (17, 3), (17, 7)),
        ((17, 13), (17, 17), (13, 17)),
        ((7, 17), (3, 17), (3, 13)),
    ),
    "follow": (
        (
            (2, 10),
            (6, 6),
            (10, 5),
            (14, 6),
            (18, 10),
            (14, 14),
            (10, 15),
            (6, 14),
            (2, 10),
        ),
        ((10, 8), (12, 10), (10, 12), (8, 10), (10, 8)),
    ),
    "target": (
        ((3, 7), (3, 3), (7, 3)),
        ((13, 3), (17, 3), (17, 7)),
        ((17, 13), (17, 17), (13, 17)),
        ((7, 17), (3, 17), (3, 13)),
        ((7, 10), (13, 10)),
        ((10, 7), (10, 13)),
    ),
    "keyboard": (
        ((2, 5), (18, 5), (18, 15), (2, 15), (2, 5)),
        ((5, 8), (6, 8)),
        ((9, 8), (10, 8)),
        ((13, 8), (14, 8)),
        ((6, 12), (14, 12)),
    ),
    "radio": (
        ((4, 7), (4, 17), (16, 17), (16, 7), (4, 7)),
        ((5, 7), (7, 3), (11, 3)),
        ((6, 12), (8, 12)),
        ((7, 11), (7, 13)),
        ((12, 12), (14, 12)),
        ((13, 11), (13, 13)),
    ),
}


def app_icon() -> QIcon:
    # Keep the full-resolution PNG out of the desktop's window icon property.
    source = QIcon(str(PROJECT_ROOT / "assets/hunter_sim.png"))
    logo = QIcon()
    for size in (16, 24, 32, 48, 64, 84, 128, 256):
        logo.addPixmap(source.pixmap(QSize(size, size), 1.0))
    return logo


def icon(name: str, color: str = "#38474a", *, size: int = 18) -> QIcon:
    pixels = QPixmap(size * 2, size * 2)
    pixels.setDevicePixelRatio(2)
    pixels.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixels)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 20, size / 20)
    painter.setPen(
        QPen(
            QColor(color),
            1.55,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
    )
    for stroke in ICONS[name]:
        painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in stroke]))
    painter.end()
    return QIcon(pixels)


STYLESHEET = """
QWidget { color: #263335; font-size: 13px; }
QWidget#root { background-color: #f1f3f0; }
QScrollArea, QWidget#sidebar { background: transparent; border: none; }
QFrame[role="card"] { background: #ffffff; border: 1px solid #cfd7d3; border-radius: 12px; }
QLabel[role="brand"] { color: #182627; font-size: 23px; font-weight: 700; }
QLabel[role="section"] { color: #213032; font-size: 17px; font-weight: 700; }
QLabel[role="small"], QLabel[role="keyAction"] { color: #526365; font-size: 12px; }
QLabel[role="mono"] { color: #a3401b; font-family: "DejaVu Sans Mono", monospace;
                      font-size: 15px; font-weight: 600; }

QFrame#stage { background: #19232f; border: 1px solid #253342; border-radius: 12px; }
QLabel[role="stageTitle"] { color: #f1f4fa; font-size: 16px; font-weight: 700; }
QLabel#sceneMode { color: #a6e6cb; background: #263d39; border-radius: 5px; padding: 3px 8px; font-size: 12px; }
QLabel#sceneMode[active="true"] { color: #b8f6dc; background: #2c4941; }
QLabel#sceneMode[paused="true"] { color: #ffe1a4; background: #4b402e; }
QFrame#metricRule { background: #364553; }
QLabel[role="metricTitle"] { color: #b3c2cb; font-size: 12px; }
QLabel[role="reading"] { color: #f4f7f8; font-family: "DejaVu Sans Mono", monospace;
                        font-size: 21px; font-weight: 600; }
QLabel[role="reading"][active="true"] { color: #ffb993; }
QProgressBar#forceMeter { background: #40505d; border: none; border-radius: 2px; }
QProgressBar#forceMeter::chunk { background: #ffa777; border-radius: 2px; }

QComboBox { font-weight: 600; }
QWidget#sidebar QComboBox, QWidget#sidebar QSpinBox { min-height: 25px; }
QWidget#sidebar QPushButton { padding: 5px 10px; }
QComboBox QAbstractItemView { background: #ffffff; color: #263335; selection-background-color: #f5decc;
                             selection-color: #542910; border: 1px solid #c4cfca; }
QSpinBox:disabled, QCheckBox:disabled { color: #677675; }
QCheckBox { spacing: 7px; }
QCheckBox::indicator:unchecked { width: 13px; height: 13px; background: white;
                                border: 1px solid #889991; border-radius: 3px; }
QCheckBox::indicator:unchecked:hover { border-color: #a64721; }
QFrame#line { background: #dde4df; border: none; }

QTabBar#controlModes::tab { background: #ffffff; color: #4a595a; padding: 8px 4px;
                            border: 1px solid #cad4cf; border-radius: 7px; margin-right: 2px; }
QTabBar#controlModes::tab:last { margin: 0 0 0 2px; }
QTabBar#controlModes::tab:selected { color: #ffffff; background: #293a3a; border-color: #293a3a; font-weight: 600; }
QTabBar#controlModes::tab:disabled { color: #788482; background: #eef2ef; border-color: #e0e6e2; }
QTabBar#controlModes::tab:focus { border-color: #ba562b; }
QPushButton { color: #283637; background: #ffffff; border: 1px solid #bcc8c3; border-radius: 7px;
              padding: 7px 11px; font-weight: 600; }
QPushButton:hover { background: #eaf0eb; border-color: #849991; }
QPushButton:pressed { background: #dbe5df; }
QPushButton:focus { border-color: #a94016; }
QPushButton:disabled { color: #7b8784; background: #edf0ed; border-color: #d8dfda; }
QPushButton#pause { color: #ffffff; background: #273839; border-color: #273839; }
QPushButton#pause:hover { background: #3b5152; }
QPushButton#pause:focus { border-color: #da774e; }
QPushButton#follow, QPushButton#viewReset { color: #e1ebf3; background: #23303d; border-color: #415261;
                                           padding: 5px 9px; font-size: 12px; }
QPushButton#follow:checked { color: #e2f4ee; background: #2d4643; border-color: #52746c; }
QPushButton#follow:hover, QPushButton#viewReset:hover, QPushButton#follow:focus,
QPushButton#viewReset:focus { border-color: #8daaa7; }

QPushButton#keycap { background: #f7f9f6; border: 1px solid #ccd6cf; border-bottom: 3px solid #bdcac2; padding: 0; }
QPushButton#keycap:hover { background: #eef3ef; border-color: #8a9d92; }
QPushButton#keycap:pressed, QPushButton#keycap[active="true"] {
    background: #ffddc7; border-color: #b8562c;
}
QPushButton#keycap:disabled { background: #eef0ed; border-color: #d9dfda; }
QLabel[role="keyLetter"] { color: #233132; font-family: "DejaVu Sans Mono", monospace; font-size: 20px; font-weight: 700; }
QLabel[role="keyArrow"] { color: #964623; font-family: "DejaVu Sans"; font-size: 19px; }
QLabel[role="keyLetter"]:disabled, QLabel[role="keyArrow"]:disabled,
QLabel[role="keyAction"]:disabled { color: #7b8681; }
QLabel[role="mouseKey"] { background: #eef2ef; border-radius: 4px; padding: 2px 5px; color: #3c5048; font-size: 12px; }
QLabel[role="modeChip"] { background: #eef2ef; border-radius: 4px; padding: 3px 1px; color: #3c5048; font-size: 12px; }
QLabel[role="radioValues"] { font-family: "DejaVu Sans Mono", monospace; color: #94411d; font-weight: 600; }
QLabel[role="modeChip"][active="true"] { background: #dff2e8; color: #205b42; font-weight: 600; }
QLabel#captureStatus { background: #edf2ee; color: #455b51; padding: 8px 10px; border-radius: 5px; }
QLabel#captureStatus[active="true"] { background: #dff2e8; color: #205b42; }
QLabel#captureStatus[warning="true"] { background: #fff0dd; color: #843c14; }
QPushButton#captureAction { color: white; background: #aa451e; border-color: #aa451e; padding: 8px 11px; }
QPushButton#captureAction:hover { background: #913b19; }
QPushButton#captureAction:focus { border-color: #602910; }
QPushButton#captureAction:disabled { color: #707a74; background: #e9ede7; border-color: #d7dfd7; }
QToolTip { color: #f3f6f3; background: #263535; border: 1px solid #566a65; padding: 5px; }
QScrollBar:vertical { background: #eef1ed; width: 8px; margin: 2px 0; }
QScrollBar::handle:vertical { background: #a1b1a8; min-height: 24px; border-radius: 4px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""
