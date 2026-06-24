"""
Per-class prediction confidence bars.

Displays one coloured QProgressBar per class alongside the class name and
the numeric probability.  The bar with the highest probability is highlighted
in a bolder colour; others are muted.

Also contains a large prediction label that shows the predicted class name
and its confidence in human-readable form.
"""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QProgressBar,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

# one colour per class: vacant, 1 p, 2 p, 3 p
_COLORS_ACTIVE = ["#27AE60", "#2980B9", "#E67E22", "#C0392B"]
_COLORS_MUTED  = ["#A9DFBF", "#AED6F1", "#FAD7A0", "#F1948A"]

CLASS_NAMES = ["Vacant", "1 Person", "2 Persons", "3 Persons"]


class ConfidenceBars(QWidget):
    """
    Parameters
    ----------
    class_names : list[str]  — labels shown next to each bar
    """

    def __init__(
        self,
        class_names: list[str] = CLASS_NAMES,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._class_names = class_names
        self._bars:      list[QProgressBar] = []
        self._pct_labels: list[QLabel]      = []
        self._build_ui()

    # ── public ────────────────────────────────────────────────────────────────

    def update_probs(self, probs: np.ndarray | list[float]) -> None:
        """
        Update all bars and labels.

        Parameters
        ----------
        probs : array-like [n_classes]  — softmax probabilities summing to ~1.
        """
        probs = list(probs)
        best  = int(np.argmax(probs))

        for i, p in enumerate(probs):
            pct = int(round(p * 100))
            self._bars[i].setValue(pct)
            self._pct_labels[i].setText(f"{p:.1%}")

            color = _COLORS_ACTIVE[i] if i == best else _COLORS_MUTED[i]
            self._bars[i].setStyleSheet(self._bar_style(color))

        # update prediction label
        name = self._class_names[best] if best < len(self._class_names) else "?"
        self._pred_label.setText(name)
        self._pred_label.setStyleSheet(
            f"QLabel {{ color: {_COLORS_ACTIVE[best]}; "
            f"font-size: 36px; font-weight: bold; }}"
        )
        self._conf_label.setText(f"Confidence  {probs[best]:.1%}")

    def reset(self) -> None:
        for bar in self._bars:
            bar.setValue(0)
        for lbl in self._pct_labels:
            lbl.setText("0.0%")
        self._pred_label.setText("—")
        self._pred_label.setStyleSheet(
            "QLabel { color: #888; font-size: 36px; font-weight: bold; }"
        )
        self._conf_label.setText("")

    # ── internal ──────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(12)

        # ── large prediction display ───────────────────────────────────────────
        self._pred_label = QLabel("—")
        self._pred_label.setAlignment(Qt.AlignCenter)
        self._pred_label.setStyleSheet(
            "QLabel { color: #888; font-size: 36px; font-weight: bold; }"
        )

        self._conf_label = QLabel("")
        self._conf_label.setAlignment(Qt.AlignCenter)
        self._conf_label.setStyleSheet("QLabel { color: #555; font-size: 13px; }")

        outer.addWidget(self._pred_label)
        outer.addWidget(self._conf_label)

        # divider
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("color: #ccc;")
        outer.addWidget(line)

        # ── per-class bars ─────────────────────────────────────────────────────
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)

        for i, name in enumerate(self._class_names):
            name_lbl = QLabel(name)
            name_lbl.setFixedWidth(90)

            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedHeight(22)
            bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            bar.setStyleSheet(self._bar_style(_COLORS_MUTED[i]))

            pct_lbl = QLabel("0.0%")
            pct_lbl.setFixedWidth(50)
            pct_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

            grid.addWidget(name_lbl, i, 0)
            grid.addWidget(bar,      i, 1)
            grid.addWidget(pct_lbl,  i, 2)

            self._bars.append(bar)
            self._pct_labels.append(pct_lbl)

        outer.addLayout(grid)
        outer.addStretch()

    @staticmethod
    def _bar_style(color: str) -> str:
        return (
            f"QProgressBar {{ border: 1px solid #ccc; border-radius: 4px; "
            f"background: #f0f0f0; }}"
            f"QProgressBar::chunk {{ background: {color}; border-radius: 3px; }}"
        )
