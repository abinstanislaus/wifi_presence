"""
Record Tab — data collection with pre/post countdown timers.

State machine
─────────────
    IDLE ──[Start]──► PRE_TIMER (10 s, "exit room")
                           │ finished
                           ▼
                      RECORDING  (user duration)
                           │ finished / auto-stop
                           ▼
                      POST_TIMER (3 s, "ending…")
                           │ finished
                           ▼
                         IDLE  ← data saved, summary refreshed

Cancel during PRE_TIMER or RECORDING → back to IDLE immediately.

Dataset layout written by this tab:
    datasets/{room}/{class_file}.npy   — shape [N, 2*n_sub], appended each session
"""

from __future__ import annotations

import time
from enum import Enum, auto
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gui.widgets.csi_live_plot import CSILivePlot
from gui.widgets.countdown_timer import CountdownTimer

# ── constants ─────────────────────────────────────────────────────────────────
PRE_TIMER_SECS  = 10
POST_TIMER_SECS = 3

CLASS_LABELS = ["Vacant", "1 Person", "2 Persons", "3 Persons"]
CLASS_FILES  = ["vacant.npy", "one_person.npy", "two_persons.npy", "three_persons.npy"]

# Class-specific pre-timer instruction shown during the 10-second countdown.
# Vacant → leave the room.  1/2/3 Persons → people must be inside the room.
PRE_MESSAGES = [
    "Please EXIT the room.\nRecording  'Vacant'  starts in:",
    "Be inside the room with  1 person.\nRecording  '1 Person'  starts in:",
    "Be inside the room with  2 persons.\nRecording  '2 Persons'  starts in:",
    "Be inside the room with  3 persons.\nRecording  '3 Persons'  starts in:",
]


class _State(Enum):
    IDLE       = auto()
    PRE_TIMER  = auto()
    RECORDING  = auto()
    POST_TIMER = auto()


class RecordTab(QWidget):
    # emitted when a recording session finishes so main window can log it
    session_saved = pyqtSignal(str, int, int)   # (class_name, n_new, n_total)

    def __init__(self, main_window) -> None:
        super().__init__()
        self._mw    = main_window
        self._state = _State.IDLE

        # recording timing
        self._rec_duration = 120   # seconds
        self._rec_elapsed  = 0
        self._rec_timer    = QTimer(self)
        self._rec_timer.setInterval(1000)
        self._rec_timer.timeout.connect(self._rec_tick)

        self._build_ui()

    # ── build ─────────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)

        splitter = QSplitter(Qt.Horizontal)

        # ── left: live CSI plot ────────────────────────────────────────────────
        self.csi_plot = CSILivePlot()
        splitter.addWidget(self.csi_plot)

        # ── right: controls (wrapped in scroll so nothing is ever clipped) ─────
        right_content = QWidget()
        right_layout = QVBoxLayout(right_content)
        right_layout.setSpacing(12)

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QScrollArea.NoFrame)
        right_scroll.setWidget(right_content)
        right_scroll.setMaximumWidth(360)
        right = right_scroll

        # class selector
        class_box = QGroupBox("Select Recording Class")
        class_layout = QVBoxLayout(class_box)
        self._class_group = QButtonGroup(self)
        self._class_radios: list[QRadioButton] = []
        for i, label in enumerate(CLASS_LABELS):
            rb = QRadioButton(label)
            rb.setFont(QFont("", 11))
            self._class_group.addButton(rb, i)
            class_layout.addWidget(rb)
            self._class_radios.append(rb)
        self._class_radios[0].setChecked(True)

        # duration
        dur_box   = QGroupBox("Recording Duration")
        dur_layout = QHBoxLayout(dur_box)
        dur_layout.addWidget(QLabel("Duration:"))
        self._dur_spin = QSpinBox()
        self._dur_spin.setRange(30, 600)
        self._dur_spin.setValue(120)
        self._dur_spin.setSuffix("  s")
        self._dur_spin.setFixedWidth(90)
        dur_layout.addWidget(self._dur_spin)
        dur_layout.addStretch()

        # stacked: idle controls / countdown / recording progress
        self._stack = QStackedWidget()

        # page 0 — Start button
        page_idle = QWidget()
        idle_lay  = QVBoxLayout(page_idle)
        self._start_btn = QPushButton("▶  Start Recording")
        self._start_btn.setFixedHeight(44)
        self._start_btn.setFont(QFont("", 12, QFont.Bold))
        self._start_btn.setStyleSheet(
            "QPushButton { background: #27AE60; color: white; border-radius: 6px; }"
            "QPushButton:hover { background: #229954; }"
        )
        self._start_btn.clicked.connect(self._on_start)
        idle_lay.addWidget(self._start_btn)
        idle_lay.addStretch()

        # page 1 — countdown timer
        self._countdown = CountdownTimer()
        self._countdown.finished.connect(self._on_countdown_finished)
        self._countdown.cancelled.connect(self._on_cancel)

        # page 2 — recording progress
        page_rec = QWidget()
        rec_lay  = QVBoxLayout(page_rec)

        self._rec_label = QLabel("Recording…")
        self._rec_label.setFont(QFont("", 12, QFont.Bold))
        self._rec_label.setStyleSheet("color: #C0392B;")

        self._rec_progress = QProgressBar()
        self._rec_progress.setRange(0, 100)
        self._rec_progress.setValue(0)
        self._rec_progress.setFixedHeight(22)
        self._rec_progress.setStyleSheet(
            "QProgressBar { border: 1px solid #ccc; border-radius: 4px; }"
            "QProgressBar::chunk { background: #C0392B; border-radius: 3px; }"
        )

        self._rec_time_lbl = QLabel("00:00 / 02:00")
        self._rec_time_lbl.setAlignment(Qt.AlignCenter)

        self._stop_btn = QPushButton("■  Stop Early")
        self._stop_btn.setFixedHeight(36)
        self._stop_btn.setStyleSheet(
            "QPushButton { background: #E74C3C; color: white; border-radius: 4px; }"
        )
        self._stop_btn.clicked.connect(self._on_cancel)

        rec_lay.addWidget(self._rec_label)
        rec_lay.addWidget(self._rec_progress)
        rec_lay.addWidget(self._rec_time_lbl)
        rec_lay.addWidget(self._stop_btn)
        rec_lay.addStretch()

        self._stack.addWidget(page_idle)         # index 0
        self._stack.addWidget(self._countdown)   # index 1
        self._stack.addWidget(page_rec)          # index 2

        right_layout.addWidget(class_box)
        right_layout.addWidget(dur_box)
        right_layout.addWidget(self._stack)
        right_layout.addStretch()

        splitter.addWidget(right)
        splitter.setSizes([700, 300])

        root.addWidget(splitter)

        # ── dataset summary ────────────────────────────────────────────────────
        summary_box = QGroupBox("Dataset Summary  (current room)")
        summary_lay = QVBoxLayout(summary_box)
        self._summary_table = QTableWidget(len(CLASS_LABELS), 2)
        self._summary_table.setHorizontalHeaderLabels(["Class", "Raw Samples"])
        self._summary_table.setMaximumHeight(130)
        self._summary_table.horizontalHeader().setStretchLastSection(True)
        self._summary_table.setEditTriggers(QTableWidget.NoEditTriggers)
        for i, lbl in enumerate(CLASS_LABELS):
            self._summary_table.setItem(i, 0, QTableWidgetItem(lbl))
            self._summary_table.setItem(i, 1, QTableWidgetItem("0"))
        summary_lay.addWidget(self._summary_table)
        root.addWidget(summary_box)

        self._refresh_summary()

    # ── state transitions ─────────────────────────────────────────────────────

    def _on_start(self) -> None:
        if not self._mw.serial_reader:
            QMessageBox.warning(self, "Not Connected", "Connect to the ESP32 first.")
            return
        if not self._mw.room_name.strip():
            QMessageBox.warning(self, "No Room", "Enter a room name in the header.")
            return

        self._rec_duration = self._dur_spin.value()
        cls_idx = self._selected_class()
        self._state = _State.PRE_TIMER
        self._stack.setCurrentIndex(1)
        self._countdown.start(
            PRE_TIMER_SECS,
            PRE_MESSAGES[cls_idx],
            show_cancel=True,
            accent_color="#E74C3C",
        )

    def _on_countdown_finished(self) -> None:
        if self._state == _State.PRE_TIMER:
            self._start_recording()
        elif self._state == _State.POST_TIMER:
            self._finalise_recording()

    def _start_recording(self) -> None:
        self._state       = _State.RECORDING
        self._rec_elapsed = 0
        self._stack.setCurrentIndex(2)

        cls_name = CLASS_LABELS[self._selected_class()]
        self._rec_label.setText(f"Recording  '{cls_name}'…")
        self._rec_progress.setValue(0)
        self._rec_time_lbl.setText(f"00:00 / {self._fmt(self._rec_duration)}")

        if self._mw.serial_reader:
            self._mw.serial_reader.start_recording()
        self._rec_timer.start()

    def _rec_tick(self) -> None:
        self._rec_elapsed += 1
        pct = int(self._rec_elapsed / self._rec_duration * 100)
        self._rec_progress.setValue(min(pct, 100))
        self._rec_time_lbl.setText(
            f"{self._fmt(self._rec_elapsed)} / {self._fmt(self._rec_duration)}"
        )
        if self._rec_elapsed >= self._rec_duration:
            self._rec_timer.stop()
            self._begin_post_timer()

    def _begin_post_timer(self) -> None:
        self._state = _State.POST_TIMER
        self._stack.setCurrentIndex(1)
        self._countdown.start(
            POST_TIMER_SECS,
            "Recording ending…",
            show_cancel=False,
            accent_color="#E67E22",
        )

    def _finalise_recording(self) -> None:
        """Stop recording, save data, refresh summary."""
        data = None
        if self._mw.serial_reader:
            data = self._mw.serial_reader.stop_recording()

        self._state = _State.IDLE
        self._stack.setCurrentIndex(0)

        if data is None or data.ndim < 2 or len(data) == 0:
            QMessageBox.warning(self, "No Data", "No CSI samples were captured.")
            return

        cls_idx   = self._selected_class()
        cls_file  = CLASS_FILES[cls_idx]
        cls_name  = CLASS_LABELS[cls_idx]
        save_path = self._dataset_dir() / cls_file

        save_path.parent.mkdir(parents=True, exist_ok=True)
        if save_path.exists():
            existing = np.load(save_path)
            combined = np.vstack([existing, data])
        else:
            combined = data
        np.save(save_path, combined)

        n_new   = len(data)
        n_total = len(combined)
        self._refresh_summary()
        self.session_saved.emit(cls_name, n_new, n_total)
        QMessageBox.information(
            self, "Saved",
            f"Saved {n_new} samples for '{cls_name}'.\n"
            f"Total for this class: {n_total} samples.",
        )

    def _on_cancel(self) -> None:
        self._rec_timer.stop()
        self._countdown.stop()
        if self._state == _State.RECORDING and self._mw.serial_reader:
            self._mw.serial_reader.stop_recording()   # discard data
        self._state = _State.IDLE
        self._stack.setCurrentIndex(0)

    # ── helpers ───────────────────────────────────────────────────────────────

    def _selected_class(self) -> int:
        return self._class_group.checkedId()

    def _dataset_dir(self) -> Path:
        from pathlib import Path as _P
        root = _P(__file__).resolve().parents[2]
        return root / "datasets" / self._mw.room_name.strip()

    def _refresh_summary(self) -> None:
        d = self._dataset_dir()
        for i, fname in enumerate(CLASS_FILES):
            path = d / fname
            count = 0
            if path.exists():
                try:
                    arr = np.load(path, mmap_mode="r")
                    count = len(arr)
                except Exception:
                    count = 0
            self._summary_table.setItem(i, 1, QTableWidgetItem(f"{count:,}"))

    @staticmethod
    def _fmt(seconds: int) -> str:
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    # called by main window data timer
    def push_csi(self, amp: np.ndarray) -> None:
        self.csi_plot.push(amp)
