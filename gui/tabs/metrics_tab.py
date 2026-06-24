"""
Metrics Tab — displays post-training evaluation results.

Populated by TrainTab._on_complete() which calls show_metrics(final_metrics).

Layout
──────
    Top-left : per-class precision / recall / F1 / support table
    Top-right: confusion matrix (coloured QTableWidget)
    Bottom   : overall accuracy label + Save Model button
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

_CELL_COLORS = [
    QColor(39,  174, 96,  80),   # green — vacant
    QColor(41,  128, 185, 80),   # blue  — 1 person
    QColor(230, 126, 34,  80),   # orange— 2 persons
    QColor(192, 57,  43,  80),   # red   — 3 persons
]


class MetricsTab(QWidget):
    def __init__(self, main_window) -> None:
        super().__init__()
        self._mw           = main_window
        self._final_metrics: dict | None = None
        self._build_ui()

    # ── build ─────────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # placeholder shown before training
        self._placeholder = QLabel(
            "No metrics yet.\nTrain a model first (Train tab)."
        )
        self._placeholder.setAlignment(Qt.AlignCenter)
        self._placeholder.setStyleSheet("color:#aaa; font-size:14px;")
        root.addWidget(self._placeholder)

        # content (hidden until show_metrics is called)
        self._content = QWidget()
        self._content.hide()
        content_lay = QVBoxLayout(self._content)
        content_lay.setContentsMargins(0, 0, 0, 0)

        # overall accuracy banner
        self._acc_label = QLabel("Overall Accuracy:  —")
        self._acc_label.setFont(QFont("", 16, QFont.Bold))
        self._acc_label.setAlignment(Qt.AlignCenter)
        self._acc_label.setStyleSheet("color:#2C3E50; padding:6px;")
        content_lay.addWidget(self._acc_label)

        # splitter: left = per-class table, right = confusion matrix
        splitter = QSplitter(Qt.Horizontal)

        # per-class metrics table
        pc_box = QGroupBox("Per-Class Metrics")
        pc_lay = QVBoxLayout(pc_box)
        self._pc_table = QTableWidget(0, 4)
        self._pc_table.setHorizontalHeaderLabels(
            ["Class", "Precision", "Recall", "F1"]
        )
        self._pc_table.horizontalHeader().setStretchLastSection(True)
        self._pc_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._pc_table.setAlternatingRowColors(True)
        pc_lay.addWidget(self._pc_table)
        splitter.addWidget(pc_box)

        # confusion matrix
        cm_box = QGroupBox("Confusion Matrix  (rows = True, cols = Predicted)")
        cm_lay = QVBoxLayout(cm_box)
        self._cm_table = QTableWidget(0, 0)
        self._cm_table.setEditTriggers(QTableWidget.NoEditTriggers)
        cm_lay.addWidget(self._cm_table)
        splitter.addWidget(cm_box)

        splitter.setSizes([400, 500])
        content_lay.addWidget(splitter)

        # save model button
        save_row = QHBoxLayout()
        save_row.addStretch()
        self._save_btn = QPushButton("💾  Save Model")
        self._save_btn.setFixedHeight(38)
        self._save_btn.setFixedWidth(160)
        self._save_btn.setFont(QFont("", 11))
        self._save_btn.setStyleSheet(
            "QPushButton { background:#27AE60; color:white; border-radius:6px; }"
            "QPushButton:hover { background:#229954; }"
        )
        self._save_btn.clicked.connect(self._on_save)
        save_row.addWidget(self._save_btn)
        save_row.addStretch()
        content_lay.addLayout(save_row)

        root.addWidget(self._content)

    # ── public ────────────────────────────────────────────────────────────────

    def show_metrics(self, final_metrics: dict) -> None:
        """
        Populate all widgets from trainer.py's final_metrics payload.

        final_metrics keys:
            val_accuracy, confusion_matrix, per_class, n_classes, class_names
        """
        self._final_metrics = final_metrics
        self._placeholder.hide()
        self._content.show()

        acc         = final_metrics.get("val_accuracy", 0)
        class_names = final_metrics.get("class_names", [])
        per_class   = final_metrics.get("per_class",   {})
        cm          = final_metrics.get("confusion_matrix", [])

        # ── accuracy banner ───────────────────────────────────────────────────
        self._acc_label.setText(f"Overall Accuracy:  {acc:.1%}")

        # ── per-class table ───────────────────────────────────────────────────
        self._pc_table.setRowCount(len(class_names))
        for i, name in enumerate(class_names):
            stats = per_class.get(name, {})
            self._pc_table.setItem(i, 0, QTableWidgetItem(name))
            self._pc_table.setItem(i, 1, QTableWidgetItem(f"{stats.get('precision',0):.3f}"))
            self._pc_table.setItem(i, 2, QTableWidgetItem(f"{stats.get('recall',   0):.3f}"))
            self._pc_table.setItem(i, 3, QTableWidgetItem(f"{stats.get('f1',       0):.3f}"))
            color = _CELL_COLORS[i] if i < len(_CELL_COLORS) else QColor(200, 200, 200)
            for col in range(4):
                item = self._pc_table.item(i, col)
                if item:
                    item.setBackground(color)

        # ── confusion matrix ───────────────────────────────────────────────────
        n = len(cm)
        self._cm_table.setRowCount(n)
        self._cm_table.setColumnCount(n)
        self._cm_table.setHorizontalHeaderLabels(class_names)
        self._cm_table.setVerticalHeaderLabels(class_names)

        if n > 0:
            cm_arr   = np.array(cm, dtype=float)
            row_sums = cm_arr.sum(axis=1, keepdims=True)
            row_sums = np.where(row_sums == 0, 1, row_sums)
            cm_norm  = cm_arr / row_sums

            for r in range(n):
                for c in range(n):
                    val  = int(cm_arr[r, c])
                    pct  = cm_norm[r, c]
                    item = QTableWidgetItem(f"{val}\n({pct:.0%})")
                    item.setTextAlignment(Qt.AlignCenter)
                    # diagonal = correct predictions → green; off-diagonal → red tint
                    if r == c:
                        intensity = int(60 + 180 * pct)
                        item.setBackground(QColor(46, 204, 113, intensity))
                    else:
                        intensity = int(60 + 180 * pct)
                        item.setBackground(QColor(231, 76, 60, intensity))
                    self._cm_table.setItem(r, c, item)

        self._cm_table.resizeColumnsToContents()
        self._cm_table.resizeRowsToContents()

    # ── save model ────────────────────────────────────────────────────────────

    def _on_save(self) -> None:
        room = self._mw.room_name.strip()
        if not room:
            QMessageBox.warning(self, "No Room", "Set a room name in the header first.")
            return

        root       = Path(__file__).resolve().parents[2]
        model_src  = root / "models" / room / "model.keras"
        meta_src   = root / "models" / room / "metadata.json"

        if not model_src.exists():
            QMessageBox.warning(
                self, "No Model",
                f"model.keras not found at:\n{model_src}\n\n"
                "The training script saves here automatically."
            )
            return

        # let user choose a save folder (default: models/{room})
        dest_dir = QFileDialog.getExistingDirectory(
            self, "Choose folder to save model", str(model_src.parent)
        )
        if not dest_dir:
            return

        dest = Path(dest_dir)
        import shutil
        shutil.copy2(model_src, dest / "model.keras")
        if meta_src.exists():
            shutil.copy2(meta_src, dest / "metadata.json")

        QMessageBox.information(
            self, "Saved",
            f"Model saved to:\n{dest}\n\n"
            f"Room: {room}\n"
            f"Val accuracy: {self._final_metrics.get('val_accuracy', 0):.1%}"
        )
