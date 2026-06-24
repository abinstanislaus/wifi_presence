"""
Countdown timer widget.

Displays a large numeric countdown, a descriptive message, and an optional
cancel button.  Emits `finished` when the count reaches zero and `cancelled`
if the user aborts early.

Used in three places:
    • Record pre-timer  (10 s) — "Please exit the room"
    • Record post-timer ( 3 s) — "Recording ending…"
    • Inference test pre-timer (10 s) — "Prepare: N persons in the room"
    • Inference test post-timer (3 s) — "Test session ending…"
"""

from __future__ import annotations

from PyQt5.QtCore import QTimer, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class CountdownTimer(QWidget):
    finished  = pyqtSignal()    # emitted when countdown reaches 0
    cancelled = pyqtSignal()    # emitted when user clicks Cancel

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._seconds_left = 0
        self._timer        = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)
        self._build_ui()
        self.hide()

    # ── public ────────────────────────────────────────────────────────────────

    def start(
        self,
        seconds:      int,
        message:      str,
        show_cancel:  bool = True,
        accent_color: str  = "#E74C3C",   # red for exit-room alerts
    ) -> None:
        """
        Begin the countdown.

        Parameters
        ----------
        seconds      : total seconds to count down
        message      : descriptive text shown above the number
        show_cancel  : whether the Cancel button is visible
        accent_color : hex color for the countdown number (red/orange/green…)
        """
        self._seconds_left = seconds
        self._msg_label.setText(message)
        self._num_label.setStyleSheet(
            f"QLabel {{ color: {accent_color}; font-size: 72px; font-weight: bold; }}"
        )
        self._num_label.setText(str(seconds))
        self._cancel_btn.setVisible(show_cancel)
        self.show()
        self._timer.start()

    def stop(self) -> None:
        """Stop and hide without emitting any signal."""
        self._timer.stop()
        self.hide()

    @property
    def seconds_left(self) -> int:
        return self._seconds_left

    # ── internal ──────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)

        self._msg_label = QLabel()
        self._msg_label.setWordWrap(True)
        msg_font = QFont()
        msg_font.setPointSize(13)
        self._msg_label.setFont(msg_font)
        self._msg_label.setStyleSheet("color: #555;")

        self._num_label = QLabel("0")
        self._num_label.setAlignment(
            self._num_label.alignment() | 0x4   # Qt.AlignHCenter
        )
        self._num_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setFixedWidth(100)
        self._cancel_btn.clicked.connect(self._on_cancel)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_row.addWidget(self._cancel_btn)
        btn_row.addStretch()

        layout.addWidget(self._msg_label)
        layout.addWidget(self._num_label)
        layout.addLayout(btn_row)

    def _tick(self) -> None:
        self._seconds_left -= 1
        self._num_label.setText(str(max(self._seconds_left, 0)))
        if self._seconds_left <= 0:
            self._timer.stop()
            self.hide()
            self.finished.emit()

    def _on_cancel(self) -> None:
        self._timer.stop()
        self.hide()
        self.cancelled.emit()
