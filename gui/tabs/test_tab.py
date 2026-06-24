"""
Test Tab — evaluate a saved model against recorded datasets.

Workflow:
    1. Load a trained model  (models/{room}/model.keras)
    2. Choose which dataset folder + class files to test against
    3. Click Run Test → background QThread preprocesses + predicts
    4. Results: confidence bars (mean softmax), accuracy, per-class table,
       confusion matrix heatmap
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QLineEdit,
    QFrame,
)

_ROOT = Path(__file__).resolve().parents[2]

CLASS_LABELS = ["Vacant", "1 Person", "2 Persons", "3 Persons"]
CLASS_FILES  = ["vacant.npy", "one_person.npy", "two_persons.npy", "three_persons.npy"]


# ── Background worker ──────────────────────────────────────────────────────────

class _TestWorker(QThread):
    progress = pyqtSignal(str)
    finished = pyqtSignal(dict)   # results dict
    error    = pyqtSignal(str)

    def __init__(self, model_path: Path, dataset_dir: Path, class_mask: list) -> None:
        super().__init__()
        self._model_path  = model_path
        self._dataset_dir = dataset_dir
        self._class_mask  = class_mask

    def run(self) -> None:
        try:
            import sys
            sys.path.insert(0, str(_ROOT))
            import tensorflow as tf
            from sklearn.metrics import (
                accuracy_score, classification_report, confusion_matrix
            )
            from backend.preprocessing.butterworth_filter import PreprocessingPipeline
            from backend.preprocessing.feature_extractor  import FeatureExtractor

            self.progress.emit("Loading model…")
            model = tf.keras.models.load_model(str(self._model_path), compile=False)

            pipeline  = PreprocessingPipeline()
            extractor = FeatureExtractor()

            Xs, ys, names_used, cls_indices = [], [], [], []

            for cls_idx, (fname, lbl, enabled) in enumerate(
                zip(CLASS_FILES, CLASS_LABELS, self._class_mask)
            ):
                if not enabled:
                    continue
                fpath = self._dataset_dir / fname
                if not fpath.exists():
                    self.progress.emit(f"Skipping {lbl} — not found")
                    continue

                self.progress.emit(f"Processing {lbl}…")
                raw = np.load(fpath).astype(np.float32)
                if raw.ndim != 2 or len(raw) == 0:
                    continue

                amp, phase = pipeline.process(raw)
                X_cls = extractor.extract_dataset(amp, phase)
                if len(X_cls) == 0:
                    continue

                Xs.append(X_cls)
                ys.append(np.full(len(X_cls), cls_idx, dtype=np.int32))
                names_used.append(lbl)
                cls_indices.append(cls_idx)
                self.progress.emit(f"{lbl}: {len(X_cls)} windows extracted")

            if not Xs:
                self.error.emit("No data could be extracted from selected classes.")
                return

            X = np.concatenate(Xs)
            y = np.concatenate(ys)

            self.progress.emit("Running predictions…")
            y_prob = model.predict(X, batch_size=64, verbose=0)   # [N, n_classes]

            # mean softmax probabilities for the confidence bars
            # use model's n_classes dimension
            mean_probs = y_prob.mean(axis=0).tolist()

            y_pred = np.argmax(y_prob, axis=1)

            # remap original class indices to contiguous 0..K-1 for sklearn
            label_map     = {old: new for new, old in enumerate(cls_indices)}
            y_remap       = np.array([label_map[v] for v in y])
            y_pred_remap  = np.array([label_map.get(v, len(cls_indices)) for v in y_pred])

            acc    = float(accuracy_score(y_remap, y_pred_remap))
            cm     = confusion_matrix(
                y_remap, y_pred_remap,
                labels=list(range(len(names_used)))
            ).tolist()
            report = classification_report(
                y_remap, y_pred_remap,
                target_names=names_used,
                output_dict=True,
                zero_division=0,
            )

            per_class = {}
            for name in names_used:
                if name in report:
                    per_class[name] = {
                        "precision": round(report[name]["precision"], 4),
                        "recall":    round(report[name]["recall"],    4),
                        "f1":        round(report[name]["f1-score"],  4),
                        "support":   int(report[name]["support"]),
                    }

            self.finished.emit({
                "accuracy":         round(acc, 4),
                "mean_probs":       mean_probs,
                "confusion_matrix": cm,
                "per_class":        per_class,
                "class_names":      names_used,
                "n_model_classes":  y_prob.shape[1],
            })

        except Exception:
            import traceback
            self.error.emit(traceback.format_exc())


# ── Test Tab ───────────────────────────────────────────────────────────────────

class TestTab(QWidget):

    def __init__(self, main_window) -> None:
        super().__init__()
        self._mw         = main_window
        self._model_path: Path | None = None
        self._worker: _TestWorker | None = None
        self._build_ui()

    # ── UI ────────────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)

        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        root.addWidget(self._build_model_box())
        root.addWidget(self._build_dataset_box())
        root.addWidget(self._build_run_row())

        # results split: confidence bars on left, metrics on right
        results_row = QHBoxLayout()
        results_row.addWidget(self._build_confidence_box(), stretch=2)
        results_row.addWidget(self._build_metrics_box(),    stretch=3)
        root.addLayout(results_row)

        root.addWidget(self._build_cm_box())
        root.addStretch()

        scroll.setWidget(content)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    # ── section builders ──────────────────────────────────────────────────────

    def _build_model_box(self) -> QGroupBox:
        box = QGroupBox("1 — Load Model")
        lay = QVBoxLayout(box)

        row = QHBoxLayout()
        row.addWidget(QLabel("Room:"))
        self._model_room_edit = QLineEdit()
        self._model_room_edit.setPlaceholderText("bedroom")
        self._model_room_edit.setFixedWidth(120)
        self._model_room_edit.textChanged.connect(self._on_model_room_changed)
        row.addWidget(self._model_room_edit)

        self._load_model_btn = QPushButton("Load Room Model")
        self._load_model_btn.setStyleSheet(
            "QPushButton{background:#2980B9;color:white;border-radius:4px;padding:4px 10px;}"
            "QPushButton:hover{background:#2471A3;}"
        )
        self._load_model_btn.clicked.connect(self._on_load_model)
        row.addWidget(self._load_model_btn)

        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._on_browse_model)
        row.addWidget(browse_btn)
        row.addStretch()
        lay.addLayout(row)

        self._model_status_lbl = QLabel("No model loaded")
        self._model_status_lbl.setStyleSheet("color:#888; font-size:11px;")
        lay.addWidget(self._model_status_lbl)
        return box

    def _build_dataset_box(self) -> QGroupBox:
        box = QGroupBox("2 — Select Test Dataset")
        lay = QVBoxLayout(box)

        row = QHBoxLayout()
        row.addWidget(QLabel("Dataset room:"))
        self._ds_room_edit = QLineEdit()
        self._ds_room_edit.setPlaceholderText("bedroom")
        self._ds_room_edit.setFixedWidth(120)
        self._ds_room_edit.textChanged.connect(self._refresh_dataset_info)
        row.addWidget(self._ds_room_edit)
        row.addStretch()
        lay.addLayout(row)

        self._class_checks: list[QCheckBox] = []
        self._class_info_lbls: list[QLabel] = []
        for lbl in CLASS_LABELS:
            r = QHBoxLayout()
            cb = QCheckBox(lbl)
            cb.setChecked(True)
            cb.setMinimumWidth(120)
            self._class_checks.append(cb)
            r.addWidget(cb)
            info = QLabel("—")
            info.setStyleSheet("color:#666; font-size:11px;")
            self._class_info_lbls.append(info)
            r.addWidget(info)
            r.addStretch()
            lay.addLayout(r)
        return box

    def _build_run_row(self) -> QWidget:
        w   = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)

        self._run_btn = QPushButton("▶  Run Test")
        self._run_btn.setFixedHeight(40)
        self._run_btn.setFont(QFont("", 11, QFont.Bold))
        self._run_btn.setStyleSheet(
            "QPushButton{background:#27AE60;color:white;border-radius:6px;}"
            "QPushButton:hover{background:#229954;}"
            "QPushButton:disabled{background:#aaa;}"
        )
        self._run_btn.clicked.connect(self._on_run)
        lay.addWidget(self._run_btn)

        self._progress_lbl = QLabel("")
        self._progress_lbl.setStyleSheet("color:#555; font-size:11px; margin-left:8px;")
        lay.addWidget(self._progress_lbl)
        lay.addStretch()
        return w

    def _build_confidence_box(self) -> QGroupBox:
        """Confidence bars — shows mean softmax probabilities across test samples."""
        box = QGroupBox("Mean Prediction Confidence")
        lay = QVBoxLayout(box)

        # big prediction label
        self._pred_lbl = QLabel("—")
        self._pred_lbl.setFont(QFont("", 22, QFont.Bold))
        self._pred_lbl.setAlignment(Qt.AlignCenter)
        lay.addWidget(self._pred_lbl)

        self._conf_lbl = QLabel("")
        self._conf_lbl.setAlignment(Qt.AlignCenter)
        self._conf_lbl.setStyleSheet("font-size:12px; color:#555;")
        lay.addWidget(self._conf_lbl)

        sep = QFrame(); sep.setFrameShape(QFrame.HLine)
        lay.addWidget(sep)

        # import the reusable widget
        from gui.widgets.confidence_bars import ConfidenceBars
        self._conf_bars = ConfidenceBars(CLASS_LABELS)
        lay.addWidget(self._conf_bars)

        return box

    def _build_metrics_box(self) -> QGroupBox:
        box = QGroupBox("Per-Class Metrics")
        lay = QVBoxLayout(box)

        self._acc_lbl = QLabel("Test Accuracy: —")
        self._acc_lbl.setFont(QFont("", 15, QFont.Bold))
        self._acc_lbl.setAlignment(Qt.AlignCenter)
        lay.addWidget(self._acc_lbl)

        self._result_table = QTableWidget(0, 5)
        self._result_table.setHorizontalHeaderLabels(
            ["Class", "Precision", "Recall", "F1", "Samples"]
        )
        self._result_table.horizontalHeader().setStretchLastSection(True)
        self._result_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._result_table.setAlternatingRowColors(True)
        lay.addWidget(self._result_table)
        return box

    def _build_cm_box(self) -> QGroupBox:
        box = QGroupBox("Confusion Matrix  (rows = true class,  cols = predicted class)")
        lay = QVBoxLayout(box)
        self._cm_table = QTableWidget(0, 0)
        self._cm_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._cm_table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._cm_table.setMaximumHeight(200)
        lay.addWidget(self._cm_table)
        return box

    # ── model loading ─────────────────────────────────────────────────────────

    def _on_model_room_changed(self) -> None:
        self._model_path = None
        self._model_status_lbl.setText("No model loaded")
        self._model_status_lbl.setStyleSheet("color:#888; font-size:11px;")

    def _on_load_model(self) -> None:
        room = self._model_room_edit.text().strip()
        if not room:
            QMessageBox.warning(self, "No Room", "Enter a room name first.")
            return
        self._load_from_path(_ROOT / "models" / room / "model.keras", room)

    def _on_browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select model.keras", str(_ROOT / "models"),
            "Keras Model (*.keras)"
        )
        if path:
            self._load_from_path(Path(path), room=None)

    def _load_from_path(self, path: Path, room: str | None) -> None:
        if not path.exists():
            QMessageBox.warning(self, "Not Found", f"Model not found:\n{path}")
            return

        meta_path = path.parent / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            val_acc  = meta.get("val_accuracy", 0)
            trained  = meta.get("trained_at", "")
            info = (
                f"✓  {meta.get('room', path.parent.name)} model loaded"
                f"   |   val acc {val_acc:.1%}   |   {trained}"
            )
        else:
            info = f"✓  Model loaded: {path.name}"

        self._model_path = path
        self._model_status_lbl.setText(info)
        self._model_status_lbl.setStyleSheet("color:#27AE60; font-size:11px;")

        # auto-fill dataset room
        if room and not self._ds_room_edit.text().strip():
            self._ds_room_edit.setText(room)
            self._refresh_dataset_info()

    # ── dataset info ──────────────────────────────────────────────────────────

    def _refresh_dataset_info(self) -> None:
        room = self._ds_room_edit.text().strip()
        for i, fname in enumerate(CLASS_FILES):
            if not room:
                self._class_info_lbls[i].setText("—")
                continue
            fpath = _ROOT / "datasets" / room / fname
            if fpath.exists():
                try:
                    arr = np.load(fpath, mmap_mode="r")
                    est = max(0, (len(arr) - 200) // 20 + 1)
                    self._class_info_lbls[i].setText(
                        f"{len(arr):,} raw  (~{est:,} windows)"
                    )
                except Exception:
                    self._class_info_lbls[i].setText("read error")
            else:
                self._class_info_lbls[i].setText("not recorded yet")

    # ── run test ──────────────────────────────────────────────────────────────

    def _on_run(self) -> None:
        if self._model_path is None:
            QMessageBox.warning(self, "No Model", "Load a model first.")
            return
        room = self._ds_room_edit.text().strip()
        if not room:
            QMessageBox.warning(self, "No Dataset", "Enter a dataset room name.")
            return
        dataset_dir = _ROOT / "datasets" / room
        if not dataset_dir.exists():
            QMessageBox.warning(self, "Not Found",
                                f"Dataset folder not found:\n{dataset_dir}")
            return
        class_mask = [cb.isChecked() for cb in self._class_checks]
        if not any(class_mask):
            QMessageBox.warning(self, "No Classes", "Select at least one class.")
            return

        self._run_btn.setEnabled(False)
        self._acc_lbl.setText("Test Accuracy: running…")
        self._acc_lbl.setStyleSheet("color:#555;")
        self._pred_lbl.setText("…")
        self._conf_lbl.setText("")
        self._result_table.setRowCount(0)
        self._cm_table.setRowCount(0)
        self._cm_table.setColumnCount(0)

        self._worker = _TestWorker(self._model_path, dataset_dir, class_mask)
        self._worker.progress.connect(lambda m: self._progress_lbl.setText(m))
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_finished(self, results: dict) -> None:
        self._run_btn.setEnabled(True)
        self._progress_lbl.setText("Done")

        acc          = results["accuracy"]
        per_class    = results["per_class"]
        cm           = results["confusion_matrix"]
        class_names  = results["class_names"]
        mean_probs   = results["mean_probs"]          # [n_model_classes]
        n_model_cls  = results["n_model_classes"]

        # ── overall accuracy ───────────────────────────────────────────────────
        self._acc_lbl.setText(f"Test Accuracy:  {acc:.1%}")
        color = "#27AE60" if acc >= 0.80 else "#E67E22" if acc >= 0.60 else "#E74C3C"
        self._acc_lbl.setStyleSheet(
            f"color:{color}; font-size:16px; font-weight:bold;"
        )

        # ── confidence bars — mean softmax probabilities ───────────────────────
        # pad/truncate mean_probs to match the 4 display classes
        probs_display = np.zeros(len(CLASS_LABELS))
        for i in range(min(n_model_cls, len(CLASS_LABELS))):
            probs_display[i] = mean_probs[i] if i < len(mean_probs) else 0.0

        self._conf_bars.update_probs(probs_display.tolist())

        top_cls = int(np.argmax(probs_display))
        top_p   = float(probs_display[top_cls])
        self._pred_lbl.setText(CLASS_LABELS[top_cls])
        self._conf_lbl.setText(
            f"avg confidence  {top_p:.1%}  across {sum(r['support'] for r in per_class.values())} windows"
        )
        cls_colors = ["#27AE60", "#2980B9", "#E67E22", "#E74C3C"]
        self._pred_lbl.setStyleSheet(
            f"color:{cls_colors[top_cls % len(cls_colors)]};"
        )

        # ── per-class table ────────────────────────────────────────────────────
        self._result_table.setRowCount(len(class_names))
        for i, name in enumerate(class_names):
            m    = per_class.get(name, {})
            vals = [
                name,
                f"{m.get('precision', 0):.3f}",
                f"{m.get('recall',    0):.3f}",
                f"{m.get('f1',        0):.3f}",
                str(m.get("support",  0)),
            ]
            for j, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignCenter)
                if j == 0:
                    item.setForeground(
                        QColor(cls_colors[i % len(cls_colors)])
                    )
                    item.setFont(QFont("", -1, QFont.Bold))
                self._result_table.setItem(i, j, item)
        self._result_table.resizeColumnsToContents()

        # ── confusion matrix ───────────────────────────────────────────────────
        n = len(class_names)
        self._cm_table.setRowCount(n)
        self._cm_table.setColumnCount(n)
        self._cm_table.setHorizontalHeaderLabels(class_names)
        self._cm_table.setVerticalHeaderLabels(class_names)

        cm_arr   = np.array(cm, dtype=float)
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_norm  = cm_arr / row_sums

        for r in range(n):
            for c in range(n):
                val  = int(cm_arr[r, c])
                norm = cm_norm[r, c]
                item = QTableWidgetItem(str(val))
                item.setTextAlignment(Qt.AlignCenter)
                if r == c:
                    intensity = int(60 + norm * 170)
                    item.setBackground(QColor(0, intensity, 0))
                    item.setForeground(QColor("white"))
                else:
                    intensity = int(norm * 220)
                    item.setBackground(QColor(intensity, 0, 0))
                    item.setForeground(
                        QColor("white") if intensity > 80 else QColor("black")
                    )
                self._cm_table.setItem(r, c, item)
        self._cm_table.resizeColumnsToContents()

    def _on_error(self, msg: str) -> None:
        self._run_btn.setEnabled(True)
        self._progress_lbl.setText("Error")
        self._acc_lbl.setText("Error")
        QMessageBox.critical(self, "Test Error", msg)
