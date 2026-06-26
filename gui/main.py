"""
Main application window — entry point for the WiFi CSI Presence Detector GUI.

Responsibilities
────────────────
• Header bar : room name, COM port selector, Connect/Disconnect
• Tab widget : Record | Train | Metrics | Inference
• Data timer : drains SerialReader.data_queue at 20 Hz and routes
               (amp, phase) to the active tab's CSI plot
• Shared state passed to all tabs via self (main_window reference)

Run with:
    python gui/main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QFont, QIcon
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

# project root on sys.path
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from backend.daq.serial_reader import SerialReader
from backend.wsl_bridge import WSLBridge

from gui.tabs.inference_tab import InferenceTab
from gui.tabs.metrics_tab import MetricsTab
from gui.tabs.record_tab import RecordTab
from gui.tabs.test_tab import TestTab
from gui.tabs.train_tab import TrainTab


class MainWindow(QMainWindow):

    DATA_POLL_MS  = 50     # drain serial queue every 50 ms (20 Hz)
    MAX_DRAIN     = 20     # max samples drained per timer tick

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("WiFi CSI Presence Detector")
        self.setMinimumSize(1280, 820)

        # ── shared state (read by all tabs via self._mw ref) ──────────────────
        self.serial_reader: SerialReader | None = None
        self.wsl_bridge   = WSLBridge(_ROOT)
        self.room_name    = ""

        self._build_ui()
        self._setup_data_timer()

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        layout.addWidget(self._build_header())

        # ── tab widget ─────────────────────────────────────────────────────────
        self.tabs = QTabWidget()
        self.tabs.setFont(QFont("", 10))

        self.record_tab    = RecordTab(self)
        self.train_tab     = TrainTab(self)
        self.metrics_tab   = MetricsTab(self)
        self.test_tab      = TestTab(self)
        self.inference_tab = InferenceTab(self)

        self.tabs.addTab(self.record_tab,    "  Record  ")
        self.tabs.addTab(self.train_tab,     "  Train   ")
        self.tabs.addTab(self.metrics_tab,   "  Metrics ")
        self.tabs.addTab(self.test_tab,      "  Test    ")
        self.tabs.addTab(self.inference_tab, "  Inference")

        self.tabs.currentChanged.connect(self._on_tab_changed)
        layout.addWidget(self.tabs)

        # ── status bar ─────────────────────────────────────────────────────────
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self._status_lbl = QLabel("Not connected")
        self._rate_lbl   = QLabel("")
        self.status_bar.addWidget(self._status_lbl)
        self.status_bar.addPermanentWidget(self._rate_lbl)

        # connect record tab signal to refresh train tab summary
        self.record_tab.session_saved.connect(self._on_session_saved)

    def _build_header(self) -> QWidget:
        box = QGroupBox()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(8, 4, 8, 4)
        lay.setSpacing(10)

        # room name
        lay.addWidget(QLabel("Room:"))
        self._room_edit = QLineEdit()
        self._room_edit.setPlaceholderText("e.g. bedroom")
        self._room_edit.setFixedWidth(130)
        self._room_edit.textChanged.connect(self._on_room_changed)
        lay.addWidget(self._room_edit)

        # separator
        sep = QFrame(); sep.setFrameShape(QFrame.VLine); sep.setStyleSheet("color:#ccc")
        lay.addWidget(sep)

        # COM port
        lay.addWidget(QLabel("COM Port:"))
        self._port_combo = QComboBox()
        self._port_combo.setFixedWidth(110)
        self._populate_ports()
        lay.addWidget(self._port_combo)

        self._refresh_port_btn = QPushButton("↻")
        self._refresh_port_btn.setFixedWidth(28)
        self._refresh_port_btn.setToolTip("Refresh COM port list")
        self._refresh_port_btn.clicked.connect(self._populate_ports)
        lay.addWidget(self._refresh_port_btn)

        # connect button
        self._connect_btn = QPushButton("Connect")
        self._connect_btn.setFixedHeight(30)
        self._connect_btn.setFixedWidth(100)
        self._connect_btn.setStyleSheet(
            "QPushButton { background:#27AE60; color:white; border-radius:4px; }"
            "QPushButton:hover { background:#229954; }"
        )
        self._connect_btn.clicked.connect(self._on_connect_toggle)
        lay.addWidget(self._connect_btn)

        # connection indicator dot
        self._dot_lbl = QLabel("●")
        self._dot_lbl.setStyleSheet("color:#aaa; font-size:18px;")
        self._dot_lbl.setToolTip("Connection status")
        lay.addWidget(self._dot_lbl)

        # ESP32 IP (populated after connect)
        self._ip_lbl = QLabel("")
        self._ip_lbl.setStyleSheet("color:#555; font-size:11px;")
        lay.addWidget(self._ip_lbl)

        lay.addStretch()
        return box

    # ── ports ─────────────────────────────────────────────────────────────────

    def _populate_ports(self) -> None:
        import serial.tools.list_ports
        ports = [p.device for p in serial.tools.list_ports.comports()]
        current = self._port_combo.currentText()
        self._port_combo.clear()
        for p in ports:
            self._port_combo.addItem(p)
        if current in ports:
            self._port_combo.setCurrentText(current)

    # ── connect / disconnect ──────────────────────────────────────────────────

    def _on_connect_toggle(self) -> None:
        if self.serial_reader is None:
            self._connect()
        else:
            self._disconnect()

    def _connect(self) -> None:
        port = self._port_combo.currentText()
        if not port:
            QMessageBox.warning(self, "No Port", "Select a COM port first.")
            return

        try:
            reader = SerialReader(port)
            reader.on_ip_received  = self._on_ip_received
            reader.on_status       = self._on_serial_status
            reader.on_first_sample = self._on_first_sample
            reader.start()
            self.serial_reader = reader
        except Exception as exc:
            QMessageBox.critical(self, "Connect Error", str(exc))
            return

        self._connect_btn.setText("Disconnect")
        self._connect_btn.setStyleSheet(
            "QPushButton { background:#E74C3C; color:white; border-radius:4px; }"
        )
        self._dot_lbl.setStyleSheet("color:#E74C3C; font-size:18px;")
        self._status_lbl.setText(f"Connected to {port} — waiting for ESP32…")

        # start live plots on record and inference tabs
        self.record_tab.csi_plot.start()
        self.inference_tab.csi_plot.start()
        self._data_timer.start()

    def _disconnect(self) -> None:
        self._data_timer.stop()
        self.record_tab.csi_plot.stop()
        self.inference_tab.csi_plot.stop()

        if self.serial_reader:
            self.serial_reader.stop()
            self.serial_reader = None

        self._connect_btn.setText("Connect")
        self._connect_btn.setStyleSheet(
            "QPushButton { background:#27AE60; color:white; border-radius:4px; }"
        )
        self._dot_lbl.setStyleSheet("color:#aaa; font-size:18px;")
        self._ip_lbl.setText("")
        self._status_lbl.setText("Disconnected")
        self._rate_lbl.setText("")

    # ── serial reader callbacks (called from reader thread — use Qt slots) ─────

    def _on_ip_received(self, ip: str) -> None:
        # safe to update label from any thread in PyQt5 for simple setText
        self._ip_lbl.setText(f"ESP32: {ip}")
        self._dot_lbl.setStyleSheet("color:#27AE60; font-size:18px;")
        self._status_lbl.setText(f"Connected — ESP32 at {ip}, UDP triggers active")

    def _on_serial_status(self, msg: str) -> None:
        self._status_lbl.setText(msg)

    def _on_first_sample(self, n_sub: int) -> None:
        self._status_lbl.setText(
            f"CSI streaming  ({n_sub} subcarriers)"
        )
        self._dot_lbl.setStyleSheet("color:#27AE60; font-size:18px;")

    # ── data routing ──────────────────────────────────────────────────────────

    def _setup_data_timer(self) -> None:
        self._data_timer = QTimer(self)
        self._data_timer.setInterval(self.DATA_POLL_MS)
        self._data_timer.timeout.connect(self._drain_queue)
        self._sample_count  = 0
        self._rate_t0       = 0.0

    def _drain_queue(self) -> None:
        if not self.serial_reader:
            return

        q       = self.serial_reader.data_queue
        active  = self.tabs.currentWidget()
        drained = 0

        while drained < self.MAX_DRAIN and not q.empty():
            try:
                ts, amp, phase = q.get_nowait()
            except Exception:
                break

            # always feed inference buffer so it stays warm even when the tab
            # is not visible — inference needs 200 samples regardless of active tab
            self.inference_tab.push_csi(amp, phase)

            # route to active tab's CSI plot
            if active is self.record_tab:
                self.record_tab.push_csi(amp)

            self._sample_count += 1
            drained += 1

        # update rate display every second
        import time
        now = time.perf_counter()
        if now - self._rate_t0 >= 1.0:
            self._rate_lbl.setText(f"{self._sample_count} Hz")
            self._sample_count = 0
            self._rate_t0      = now

    # ── tab / room changes ─────────────────────────────────────────────────────

    def _on_tab_changed(self, index: int) -> None:
        widget = self.tabs.widget(index)
        if widget is self.train_tab:
            self.train_tab.refresh_dataset_summary()

    def _on_room_changed(self, text: str) -> None:
        self.room_name = text.strip()
        self.record_tab._refresh_summary()
        self.train_tab.refresh_dataset_summary()

    def _on_session_saved(self, cls_name: str, n_new: int, n_total: int) -> None:
        self._status_lbl.setText(
            f"Saved {n_new} samples for '{cls_name}'  (total: {n_total})"
        )
        self.train_tab.refresh_dataset_summary()

    # ── close ─────────────────────────────────────────────────────────────────

    def closeEvent(self, event) -> None:
        self._disconnect()
        if self.wsl_bridge.is_running:
            self.wsl_bridge.stop()
        if self.inference_tab._bridge is not None:
            self.inference_tab._bridge.stop()
        super().closeEvent(event)


# ── entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))

    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
