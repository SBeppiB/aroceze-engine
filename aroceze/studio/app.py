"""Application entry point for Aroceze Studio."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication, QStyleFactory

from .main_window import APP_VERSION, StudioMainWindow

STYLESHEET = """
QWidget {
    background: #111219;
    color: #e7e5ef;
    font-family: "Segoe UI";
    font-size: 10pt;
}
QMenuBar, QMenu {
    background: #171820;
    color: #e7e5ef;
}
QMenu::item:selected, QMenuBar::item:selected {
    background: #302943;
}
QPushButton {
    background: #242530;
    border: 1px solid #383946;
    border-radius: 6px;
    padding: 7px 12px;
}
QPushButton:hover {
    background: #302d3d;
    border-color: #7862b8;
}
QPushButton:disabled {
    color: #686975;
    background: #1a1b22;
}
QPushButton#primaryButton {
    background: #7459bb;
    border-color: #967bd9;
    color: white;
    font-weight: 600;
    padding-left: 18px;
    padding-right: 18px;
}
QPushButton#primaryButton:hover {
    background: #8468ce;
}
QLabel#brand {
    font-size: 17pt;
    font-weight: 700;
    letter-spacing: 1px;
}
QLabel#mutedText {
    color: #a4a1b1;
    font-size: 9pt;
}
QLabel#sectionTitle {
    color: #cbbaff;
    font-weight: 600;
}
QGroupBox {
    border: 1px solid #30313d;
    border-radius: 8px;
    margin-top: 12px;
    padding: 10px 8px 8px 8px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
    color: #cbbaff;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background: #1b1c25;
    border: 1px solid #383946;
    border-radius: 5px;
    padding: 5px;
    selection-background-color: #7459bb;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #343541;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #a98cff;
    border: 1px solid #d5c7ff;
    width: 12px;
    margin: -5px 0;
    border-radius: 6px;
}
QFrame#modelNotice {
    background: #191821;
    border: 1px solid #3b334e;
    border-radius: 8px;
}
QStatusBar {
    background: #171820;
    color: #a4a1b1;
}
QScrollBar:vertical, QScrollBar:horizontal {
    background: #171820;
    border: none;
    width: 10px;
    height: 10px;
}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {
    background: #464452;
    border-radius: 4px;
    min-height: 20px;
    min-width: 20px;
}
"""


def main() -> int:
    app = QApplication(sys.argv)
    app.setOrganizationName("Aroceze")
    app.setApplicationName("Aroceze Studio")
    app.setApplicationVersion(APP_VERSION)
    app.setStyle(QStyleFactory.create("Fusion"))
    app.setStyleSheet(STYLESHEET)
    window = StudioMainWindow()
    window.show()
    return app.exec()
