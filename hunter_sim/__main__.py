"""Launch the interactive robot simulation."""

import logging
from argparse import ArgumentParser
from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette, QSurfaceFormat
from PySide6.QtWidgets import QApplication, QMessageBox

from .assets import (
    DEFAULT_DEPLOY,
    DEFAULT_ROBOT,
    PROJECT_ROOT,
    ROBOT_LABELS,
    DeployAssets,
)
from .simulation import Simulation
from .theme import STYLESHEET, app_icon
from .window import MainWindow

LOGGER = logging.getLogger(__name__)


def configure_opengl() -> None:
    surface = QSurfaceFormat()
    surface.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
    surface.setVersion(3, 3)
    surface.setProfile(QSurfaceFormat.OpenGLContextProfile.CompatibilityProfile)
    # MuJoCo uses OpenGL display lists. Keep them available on Windows.
    surface.setOption(QSurfaceFormat.FormatOption.DeprecatedFunctions)
    surface.setDepthBufferSize(24)
    surface.setSamples(0)
    QSurfaceFormat.setDefaultFormat(surface)


def main() -> int:
    parser = ArgumentParser(
        prog="hunter_sim", description="Hunter130 系列的 MuJoCo 交互仿真"
    )
    parser.add_argument(
        "--robot",
        choices=ROBOT_LABELS,
        default=DEFAULT_ROBOT,
        help="启动时加载的机器人型号（默认 %(default)s）",
    )
    parser.add_argument(
        "--deploy",
        type=Path,
        default=DEFAULT_DEPLOY,
        help="hunter_deploy 仓库路径，默认使用随包资源",
    )
    args = parser.parse_args()

    configure_opengl()
    app = QApplication([])
    app.setApplicationName("hunter_sim")
    app.setWindowIcon(app_icon())
    app.setStyle("Fusion")
    for font_file in (PROJECT_ROOT / "assets/fonts").glob("NotoSansCJK-*.ttc"):
        QFontDatabase.addApplicationFont(str(font_file))
    if "Noto Sans CJK SC" in QFontDatabase.families():
        app.setFont(QFont("Noto Sans CJK SC", 10))
    palette = app.palette()
    for role, color in (
        (QPalette.ColorRole.Window, "#f1f3f0"),
        (QPalette.ColorRole.Base, "#ffffff"),
        (QPalette.ColorRole.Text, "#263335"),
        (QPalette.ColorRole.WindowText, "#263335"),
        (QPalette.ColorRole.Button, "#ffffff"),
        (QPalette.ColorRole.ButtonText, "#263335"),
        (QPalette.ColorRole.Highlight, "#315b50"),
        (QPalette.ColorRole.HighlightedText, "#ffffff"),
    ):
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET)

    deploy = args.deploy.expanduser().resolve()
    assets = DeployAssets(deploy, args.robot)
    try:
        window = MainWindow(Simulation(assets))
    except Exception as error:
        detail = f"请检查模型和策略文件。\n\n{deploy}\n{error}"
        LOGGER.exception("%s 模型加载失败", assets.label)
        QMessageBox.critical(None, f"无法加载 {assets.label}", detail)
        return 1
    window.show()
    result = app.exec()
    return 1 if window.render_error else result


if __name__ == "__main__":
    raise SystemExit(main())
