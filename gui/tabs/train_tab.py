"""
Train Tab — launches WSL2 GPU training and shows live progress.

Live display:
    - 6-cell metrics grid  (epoch, LR, train loss, val loss, train acc, val acc)
    - Dual pyqtgraph plots (loss + accuracy, both train and val)
    - Epoch progress bar
    - QScrollArea wrapper — stays usable at any window size
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont
from PyQt5.QtWidgets import (
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

CLASS_LABELS = ["Vacant", "1 Person", "2 Persons", "3 Persons"]
CLASS_FILES  = ["vacant.npy", "one_person.npy", "two_persons.npy", "three_persons.npy"]


class TrainTab(QWidget):
    _sig_progress = pyqtSignal(dict)
    _sig_complete = pyqtSignal(dict)
    _sig_error    = pyqtSignal(str)

    def __init__(self, main_window) -> None:
        super().__init__()
        self._mw = main_window

        self._sig_progress.connect(self._on_progress)
        self._sig_complete.connect(self._on_complete)
        self._sig_error.connect(self._on_error)

        bridge = self._mw.wsl_bridge
        bridge.on_progress = lambda d: self._sig_progress.emit(d)
        bridge.on_complete = lambda d: self._sig_complete.emit(d)
        bridge.on_error    = lambda e: self._sig_error.emit(e)

        self._build_ui()

    # ── build ─────────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)

        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        root.addWidget(self._build_dataset_box())
        root.addWidget(self._build_hp_box())
        root.addWidget(self._build_control_row())
        root.addWidget(self._build_metrics_grid())
        root.addWidget(self._build_plots_box())
        root.addStretch()

        scroll.setWidget(content)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    def _build_dataset_box(self) -> QGroupBox:
        box = QGroupBox("Dataset  (current room)")
        lay = QVBoxLayout(box)
        self._ds_table = QTableWidget(len(CLASS_LABELS), 3)
        self._ds_table.setHorizontalHeaderLabels(["Class", "Samples", "Status"])
        self._ds_table.setMaximumHeight(140)
        hdr = self._ds_table.horizontalHeader()
        hdr.setStretchLastSection(False)
        hdr.setSectionResizeMode(1, hdr.Stretch)
        self._ds_table.setEditTriggers(QTableWidget.NoEditTriggers)
        for i, lbl in enumerate(CLASS_LABELS):
            self._ds_table.setItem(i, 0, QTableWidgetItem(lbl))
            self._ds_table.setItem(i, 1, QTableWidgetItem("—"))
            self._ds_table.setItem(i, 2, QTableWidgetItem("✗ Missing"))
        self._ds_table.setColumnWidth(2, 90)

        self._readiness_lbl = QLabel("")
        self._readiness_lbl.setWordWrap(True)
        self._readiness_lbl.setStyleSheet("color:#E74C3C; font-size:11px; padding:2px 0;")

        lay.addWidget(self._ds_table)
        lay.addWidget(self._readiness_lbl)
        return box

    def _build_hp_box(self) -> QGroupBox:
        box  = QGroupBox("Hyperparameters")
        lay  = QHBoxLayout(box)

        def _spin(lo, hi, val):
            s = QSpinBox()
            s.setRange(lo, hi)
            s.setValue(val)
            return s

        self._epochs_spin = _spin(20, 500, 150)
        self._batch_spin  = _spin(8,  256,  32)
        self._aug_spin    = _spin(0,  10,    3)

        for label, widget in [
            ("Epochs:", self._epochs_spin),
            ("Batch:", self._batch_spin),
            ("Augmentation ×:", self._aug_spin),
        ]:
            lay.addWidget(QLabel(label))
            lay.addWidget(widget)
            lay.addSpacing(16)

        lay.addStretch()
        return box

    def _build_control_row(self) -> QWidget:
        w   = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)

        self._train_btn = QPushButton("▶  Start Training  (WSL2 GPU)")
        self._train_btn.setFixedHeight(42)
        self._train_btn.setFont(QFont("", 11, QFont.Bold))
        self._train_btn.setStyleSheet(
            "QPushButton{background:#2980B9;color:white;border-radius:6px;}"
            "QPushButton:hover{background:#2471A3;}"
            "QPushButton:disabled{background:#aaa;color:#eee;}"
        )
        self._train_btn.setEnabled(False)
        self._train_btn.setToolTip("Record all 4 classes first")
        self._train_btn.clicked.connect(self._on_start)

        self._stop_btn = QPushButton("■  Stop")
        self._stop_btn.setFixedHeight(42)
        self._stop_btn.setFixedWidth(100)
        self._stop_btn.setEnabled(False)
        self._stop_btn.setStyleSheet(
            "QPushButton{background:#E74C3C;color:white;border-radius:6px;}"
            "QPushButton:disabled{background:#aaa;}"
        )
        self._stop_btn.clicked.connect(self._on_stop)

        lay.addWidget(self._train_btn)
        lay.addWidget(self._stop_btn)
        return w

    def _build_metrics_grid(self) -> QGroupBox:
        box  = QGroupBox("Live Metrics")
        grid = QGridLayout(box)
        grid.setSpacing(8)
        grid.setContentsMargins(12, 8, 12, 8)

        # progress bar spans full width
        self._epoch_bar = QProgressBar()
        self._epoch_bar.setRange(0, 100)
        self._epoch_bar.setValue(0)
        self._epoch_bar.setFixedHeight(16)
        self._epoch_bar.setStyleSheet(
            "QProgressBar{border:1px solid #ccc;border-radius:3px;text-align:center;}"
            "QProgressBar::chunk{background:#2980B9;border-radius:2px;}"
        )
        grid.addWidget(self._epoch_bar, 0, 0, 1, 4)

        self._status_lbl = QLabel("Ready")
        self._status_lbl.setStyleSheet("color:#666; font-size:11px;")
        grid.addWidget(self._status_lbl, 1, 0, 1, 4)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color:#ddd;")
        grid.addWidget(sep, 2, 0, 1, 4)

        def _pair(name):
            lbl = QLabel(name)
            lbl.setStyleSheet("color:#666; font-size:10px;")
            val = QLabel("—")
            val.setFont(QFont("Courier", 12))
            val.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            return lbl, val

        l, self._v_epoch    = _pair("Epoch")
        grid.addWidget(l, 3, 0); grid.addWidget(self._v_epoch, 3, 1)

        l, self._v_lr       = _pair("LR")
        grid.addWidget(l, 3, 2); grid.addWidget(self._v_lr, 3, 3)

        l, self._v_tr_loss  = _pair("Train Loss")
        grid.addWidget(l, 4, 0); grid.addWidget(self._v_tr_loss, 4, 1)

        l, self._v_val_loss = _pair("Val Loss")
        grid.addWidget(l, 4, 2); grid.addWidget(self._v_val_loss, 4, 3)

        l, self._v_tr_acc   = _pair("Train Acc")
        grid.addWidget(l, 5, 0); grid.addWidget(self._v_tr_acc, 5, 1)

        l, self._v_val_acc  = _pair("Val Acc")
        grid.addWidget(l, 5, 2); grid.addWidget(self._v_val_acc, 5, 3)

        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        return box

    def _build_plots_box(self) -> QGroupBox:
        box = QGroupBox("Training Curves")
        lay = QVBoxLayout(box)
        lay.setSpacing(6)

        self._loss_plot = pg.PlotWidget(title="Loss")
        self._loss_plot.setLabel("left", "Loss")
        self._loss_plot.setLabel("bottom", "Epoch")
        self._loss_plot.setBackground("w")
        self._loss_plot.setMinimumHeight(180)
        self._loss_plot.addLegend()
        self._tr_loss_curve  = self._loss_plot.plot(
            pen=pg.mkPen("#2980B9", width=2), name="Train"
        )
        self._val_loss_curve = self._loss_plot.plot(
            pen=pg.mkPen("#E74C3C", width=2), name="Val"
        )

        self._acc_plot = pg.PlotWidget(title="Accuracy")
        self._acc_plot.setLabel("left", "Accuracy")
        self._acc_plot.setLabel("bottom", "Epoch")
        self._acc_plot.setBackground("w")
        self._acc_plot.setYRange(0, 1)
        self._acc_plot.setMinimumHeight(180)
        self._acc_plot.addLegend()
        self._tr_acc_curve  = self._acc_plot.plot(
            pen=pg.mkPen("#27AE60", width=2), name="Train"
        )
        self._val_acc_curve = self._acc_plot.plot(
            pen=pg.mkPen("#E67E22", width=2), name="Val"
        )

        lay.addWidget(self._loss_plot)
        lay.addWidget(self._acc_plot)
        return box

    # ── public ────────────────────────────────────────────────────────────────

    def refresh_dataset_summary(self) -> None:
        room = self._mw.room_name.strip()
        if not room:
            return
        root = Path(__file__).resolve().parents[2]
        for i, fname in enumerate(CLASS_FILES):
            path = root / "datasets" / room / fname
            if path.exists():
                try:
                    arr = np.load(path, mmap_mode="r")
                    n   = len(arr)
                    est = max(0, (n - 200) // 20 + 1)
                    txt = f"{n:,} raw  (~{est:,} windows)"
                    status_txt = "✓ Ready"
                    status_color = "#27AE60"
                except Exception:
                    txt = "error"
                    status_txt = "✗ Error"
                    status_color = "#E74C3C"
            else:
                txt = "—"
                status_txt = "✗ Missing"
                status_color = "#E74C3C"
            self._ds_table.setItem(i, 1, QTableWidgetItem(txt))
            status_item = QTableWidgetItem(status_txt)
            status_item.setForeground(QBrush(QColor(status_color)))
            self._ds_table.setItem(i, 2, status_item)

        self._check_ready()

    def _check_ready(self) -> None:
        room = self._mw.room_name.strip()
        if not room:
            self._train_btn.setEnabled(False)
            self._readiness_lbl.setText("Enter a room name first.")
            return

        root    = Path(__file__).resolve().parents[2]
        missing = [
            CLASS_LABELS[i]
            for i, fname in enumerate(CLASS_FILES)
            if not (root / "datasets" / room / fname).exists()
        ]

        if missing:
            self._train_btn.setEnabled(False)
            self._train_btn.setToolTip(
                "Missing classes: " + ", ".join(missing)
            )
            self._readiness_lbl.setText(
                "⚠  Cannot train yet — missing: " + ", ".join(missing)
            )
        else:
            self._train_btn.setEnabled(True)
            self._train_btn.setToolTip("")
            self._readiness_lbl.setText("")

    # ── handlers ──────────────────────────────────────────────────────────────

    def _on_start(self) -> None:
        room = self._mw.room_name.strip()
        if not room:
            QMessageBox.warning(self, "No Room", "Enter a room name in the header.")
            return

        self._train_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._status_lbl.setText("Starting WSL2 training subprocess…")
        self._epoch_bar.setValue(0)
        for v in (self._v_epoch, self._v_lr, self._v_tr_loss,
                  self._v_val_loss, self._v_tr_acc, self._v_val_acc):
            v.setText("—")
            v.setStyleSheet("")

        for c in (self._tr_loss_curve, self._val_loss_curve,
                  self._tr_acc_curve,  self._val_acc_curve):
            c.setData([], [])

        try:
            self._mw.wsl_bridge.start_training(
                room=room,
                epochs=self._epochs_spin.value(),
                batch_size=self._batch_spin.value(),
                augment_factor=self._aug_spin.value(),
            )
        except RuntimeError as exc:
            QMessageBox.critical(self, "Error", str(exc))
            self._reset_buttons()

    def _on_stop(self) -> None:
        self._mw.wsl_bridge.stop()
        self._reset_buttons()
        self._status_lbl.setText("Training stopped by user.")

    def _on_progress(self, payload: dict) -> None:
        epoch = payload.get("epoch", 0)
        total = payload.get("total_epochs", 1) or 1
        tl    = payload.get("train_loss",    0)
        vl    = payload.get("val_loss",       0)
        ta    = payload.get("train_accuracy", 0)
        va    = payload.get("val_accuracy",   0)
        lr    = payload.get("lr",             0)

        self._epoch_bar.setValue(int(epoch / total * 100))
        self._status_lbl.setText(
            f"Training on WSL2 GPU   epoch {epoch} / {total}"
        )

        self._v_epoch.setText(f"{epoch} / {total}")
        self._v_lr.setText(f"{lr:.2e}")
        self._v_tr_loss.setText(f"{tl:.4f}")
        self._v_val_loss.setText(f"{vl:.4f}")
        self._v_tr_acc.setText(f"{ta:.2%}")
        self._v_val_acc.setText(f"{va:.2%}")

        color = "#27AE60" if va >= 0.80 else "#E67E22" if va >= 0.60 else "#E74C3C"
        self._v_val_acc.setStyleSheet(f"color:{color}; font-weight:bold;")

        hist = payload.get("history", {})
        if hist:
            epochs = list(range(1, len(hist.get("train_loss", [])) + 1))
            self._tr_loss_curve.setData(epochs, hist.get("train_loss", []))
            self._val_loss_curve.setData(epochs, hist.get("val_loss",   []))
            self._tr_acc_curve.setData(epochs,   hist.get("train_accuracy", []))
            self._val_acc_curve.setData(epochs,   hist.get("val_accuracy",  []))

    def _on_complete(self, payload: dict) -> None:
        self._reset_buttons()
        final = payload.get("final_metrics", {}) or {}
        va    = final.get("val_accuracy", 0)
        self._status_lbl.setText(
            f"Training complete  —  val accuracy {va:.1%}"
        )
        self._epoch_bar.setValue(100)
        if final:
            self._mw.metrics_tab.show_metrics(final)
            self._mw.tabs.setCurrentWidget(self._mw.metrics_tab)

    def _on_error(self, msg: str) -> None:
        self._reset_buttons()
        self._status_lbl.setText(f"Error: {msg}")
        QMessageBox.critical(self, "Training Error", msg)

    def _reset_buttons(self) -> None:
        self._train_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
