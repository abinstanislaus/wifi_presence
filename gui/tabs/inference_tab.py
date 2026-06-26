"""
Inference Tab — live prediction + timed test sessions.

Two modes
─────────
A. Live Inference  (continuous)
   Load model → Start → real-time predictions displayed every 500 ms.

B. Test Session  (timed, logged)
   Select the expected class → Start Test → pre-timer (10 s) → inference
   runs for user-set duration → post-timer (3 s) → accuracy report shown.

Model prediction runs inside WSL2 via InferenceWSLBridge (binary stdin/stdout
pipe).  Preprocessing (butterworth filter, feature extraction) stays on
Windows — no TensorFlow needed on the Windows side.
"""

from __future__ import annotations

import collections
import json
import threading
from enum import Enum, auto
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QThread, QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from gui.widgets.confidence_bars import ConfidenceBars, CLASS_NAMES
from gui.widgets.csi_live_plot import CSILivePlot
from gui.widgets.countdown_timer import CountdownTimer

PRE_TIMER_SECS  = 10
POST_TIMER_SECS = 3
INFER_INTERVAL_MS = 500    # run model every 500 ms


class _State(Enum):
    IDLE       = auto()
    LOADING    = auto()
    READY      = auto()     # model loaded, not running
    LIVE       = auto()     # continuous inference
    TEST_PRE   = auto()
    TEST_RUN   = auto()
    TEST_POST  = auto()


# ── background bridge loader ──────────────────────────────────────────────────

class _BridgeLoader(QThread):
    """Start InferenceWSLBridge in a background thread; emit when ready."""
    ready  = pyqtSignal(object, dict)   # (bridge, metadata)
    failed = pyqtSignal(str)

    def __init__(self, model_path: Path, project_root: Path) -> None:
        super().__init__()
        self._path = model_path
        self._root = project_root

    def run(self) -> None:
        from backend.wsl_bridge import InferenceWSLBridge  # noqa

        bridge = InferenceWSLBridge(self._root)
        done: threading.Event = threading.Event()
        result: dict = {}

        def on_ready() -> None:
            result["ok"] = True
            done.set()

        def on_error(msg: str) -> None:
            result["error"] = msg
            done.set()

        bridge.on_ready = on_ready
        bridge.on_error = on_error

        meta: dict = {}
        meta_path = self._path.parent / "metadata.json"
        if meta_path.exists():
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
            except Exception:
                pass

        try:
            bridge.start(self._path)
        except Exception as exc:
            self.failed.emit(str(exc))
            return

        if not done.wait(timeout=60):
            bridge.stop()
            self.failed.emit("WSL2 inference worker timed out during model load")
            return

        if "error" in result:
            self.failed.emit(result["error"])
            return

        self.ready.emit(bridge, meta)


# ── inference tab ─────────────────────────────────────────────────────────────

class InferenceTab(QWidget):
    _sig_bridge_error = pyqtSignal(str)

    def __init__(self, main_window) -> None:
        super().__init__()
        self._mw     = main_window
        self._state  = _State.IDLE
        self._bridge = None   # InferenceWSLBridge when loaded
        self._meta: dict = {}

        self._sig_bridge_error.connect(self._on_bridge_crashed)

        # preprocessing objects (created lazily after n_sub is known)
        self._pipeline  = None
        self._extractor = None

        # local amplitude ring buffer for the inference window
        self._amp_buf:   collections.deque = collections.deque(maxlen=300)
        self._phase_buf: collections.deque = collections.deque(maxlen=300)

        self._predict_miss = 0   # consecutive predict() timeouts

        # test-session state
        self._test_duration    = 60
        self._test_elapsed     = 0
        self._test_expected_cls = 0
        self._test_log: list[int] = []

        self._infer_timer = QTimer(self)
        self._infer_timer.setInterval(INFER_INTERVAL_MS)
        self._infer_timer.timeout.connect(self._run_inference)

        self._test_tick_timer = QTimer(self)
        self._test_tick_timer.setInterval(1000)
        self._test_tick_timer.timeout.connect(self._test_tick)

        # poll WSL2 worker stderr into debug log every second
        self._stderr_poll_timer = QTimer(self)
        self._stderr_poll_timer.setInterval(1000)
        self._stderr_poll_timer.timeout.connect(self._poll_wsl2_stderr)
        self._stderr_poll_timer.start()
        self._stderr_idx = 0   # next unread index into bridge._stderr_lines

        self._build_ui()

    # ── build ─────────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # ── model loader bar ──────────────────────────────────────────────────
        load_box = QGroupBox("Model")
        load_lay = QHBoxLayout(load_box)

        self._model_combo = QComboBox()
        self._model_combo.setMinimumWidth(200)
        self._model_combo.setToolTip("Saved room models detected in models/ folder")

        self._refresh_btn = QPushButton("↻")
        self._refresh_btn.setFixedWidth(30)
        self._refresh_btn.setToolTip("Refresh model list")
        self._refresh_btn.clicked.connect(self._populate_model_list)

        self._browse_btn = QPushButton("Browse…")
        self._browse_btn.clicked.connect(self._on_browse)

        self._load_btn = QPushButton("Load Model")
        self._load_btn.setStyleSheet(
            "QPushButton { background:#2980B9; color:white; border-radius:4px; padding:4px 12px; }"
            "QPushButton:hover { background:#2471A3; }"
        )
        self._load_btn.clicked.connect(self._on_load)

        self._model_status_lbl = QLabel("No model loaded")
        self._model_status_lbl.setStyleSheet("color:#888;")

        load_lay.addWidget(QLabel("Room model:"))
        load_lay.addWidget(self._model_combo)
        load_lay.addWidget(self._refresh_btn)
        load_lay.addWidget(self._browse_btn)
        load_lay.addWidget(self._load_btn)
        load_lay.addWidget(self._model_status_lbl)
        load_lay.addStretch()
        root.addWidget(load_box)

        # ── main splitter ──────────────────────────────────────────────────────
        splitter = QSplitter(Qt.Horizontal)

        self.csi_plot = CSILivePlot()
        splitter.addWidget(self.csi_plot)

        right = QWidget()
        right.setMaximumWidth(380)
        right_lay = QVBoxLayout(right)
        right_lay.setSpacing(10)

        # confidence bars
        self._conf_bars = ConfidenceBars()
        right_lay.addWidget(self._conf_bars)

        self._buf_status_lbl = QLabel("")
        self._buf_status_lbl.setAlignment(Qt.AlignCenter)
        self._buf_status_lbl.setStyleSheet("color:#E67E22; font-size:11px;")
        right_lay.addWidget(self._buf_status_lbl)

        # ── Live Inference controls ────────────────────────────────────────────
        live_box = QGroupBox("Live Inference")
        live_lay = QHBoxLayout(live_box)
        self._live_start_btn = QPushButton("▶  Start")
        self._live_start_btn.setEnabled(False)
        self._live_start_btn.setStyleSheet(
            "QPushButton { background:#27AE60; color:white; border-radius:4px; padding:4px 14px; }"
            "QPushButton:hover { background:#229954; }"
            "QPushButton:disabled { background:#aaa; }"
        )
        self._live_start_btn.clicked.connect(self._on_live_start)

        self._live_stop_btn = QPushButton("■  Stop")
        self._live_stop_btn.setEnabled(False)
        self._live_stop_btn.setStyleSheet(
            "QPushButton { background:#E74C3C; color:white; border-radius:4px; padding:4px 14px; }"
            "QPushButton:disabled { background:#aaa; }"
        )
        self._live_stop_btn.clicked.connect(self._on_live_stop)

        live_lay.addWidget(self._live_start_btn)
        live_lay.addWidget(self._live_stop_btn)
        right_lay.addWidget(live_box)

        # ── Test Session controls ──────────────────────────────────────────────
        test_box   = QGroupBox("Test Session  (timed + logged)")
        test_lay   = QVBoxLayout(test_box)

        expect_row = QHBoxLayout()
        expect_row.addWidget(QLabel("Expected class:"))
        self._expect_group = QButtonGroup(self)
        self._expect_radios: list[QRadioButton] = []
        for i, name in enumerate(CLASS_NAMES):
            rb = QRadioButton(name)
            self._expect_group.addButton(rb, i)
            test_lay.addWidget(rb)
            self._expect_radios.append(rb)
        self._expect_radios[0].setChecked(True)

        dur_row = QHBoxLayout()
        dur_row.addWidget(QLabel("Test duration:"))
        self._test_dur_spin = QSpinBox()
        self._test_dur_spin.setRange(10, 300)
        self._test_dur_spin.setValue(60)
        self._test_dur_spin.setSuffix("  s")
        dur_row.addWidget(self._test_dur_spin)
        dur_row.addStretch()
        test_lay.addLayout(dur_row)

        # stacked: start button / countdown / test progress
        self._test_stack = QStackedWidget()

        page_idle = QWidget()
        idle_lay  = QVBoxLayout(page_idle)
        self._test_start_btn = QPushButton("▶  Start Test Session")
        self._test_start_btn.setEnabled(False)
        self._test_start_btn.setFixedHeight(38)
        self._test_start_btn.setStyleSheet(
            "QPushButton { background:#E67E22; color:white; border-radius:6px; }"
            "QPushButton:hover { background:#CA6F1E; }"
            "QPushButton:disabled { background:#aaa; }"
        )
        self._test_start_btn.clicked.connect(self._on_test_start)
        idle_lay.addWidget(self._test_start_btn)
        idle_lay.addStretch()

        self._test_countdown = CountdownTimer()
        self._test_countdown.finished.connect(self._on_test_countdown_done)
        self._test_countdown.cancelled.connect(self._on_test_cancel)

        page_running = QWidget()
        run_lay = QVBoxLayout(page_running)
        self._test_status_lbl = QLabel("Testing…")
        self._test_status_lbl.setFont(QFont("", 11, QFont.Bold))
        self._test_status_lbl.setStyleSheet("color:#E67E22;")
        self._test_time_lbl = QLabel("00:00 / 01:00")
        self._test_time_lbl.setAlignment(Qt.AlignCenter)
        self._test_abort_btn = QPushButton("■  Abort Test")
        self._test_abort_btn.setStyleSheet(
            "QPushButton { background:#E74C3C; color:white; border-radius:4px; }"
        )
        self._test_abort_btn.clicked.connect(self._on_test_cancel)
        run_lay.addWidget(self._test_status_lbl)
        run_lay.addWidget(self._test_time_lbl)
        run_lay.addWidget(self._test_abort_btn)
        run_lay.addStretch()

        self._test_stack.addWidget(page_idle)           # 0
        self._test_stack.addWidget(self._test_countdown) # 1
        self._test_stack.addWidget(page_running)         # 2

        test_lay.addWidget(self._test_stack)
        right_lay.addWidget(test_box)
        right_lay.addStretch()

        splitter.addWidget(right)
        splitter.setSizes([700, 360])
        root.addWidget(splitter)

        # ── debug log ─────────────────────────────────────────────────────────
        self._debug_log = QPlainTextEdit()
        self._debug_log.setReadOnly(True)
        self._debug_log.setMaximumHeight(120)
        self._debug_log.setFont(QFont("Consolas", 9))
        self._debug_log.setStyleSheet(
            "QPlainTextEdit { background:#1a1a1a; color:#00ff88; border:1px solid #333; }"
        )
        self._debug_log.setPlaceholderText("WSL2 inference log will appear here…")
        root.addWidget(self._debug_log)

        self._populate_model_list()

    # ── model management ──────────────────────────────────────────────────────

    def _populate_model_list(self) -> None:
        root  = Path(__file__).resolve().parents[2]
        items = sorted(
            [d.name for d in (root / "models").iterdir() if d.is_dir()]
            if (root / "models").exists() else []
        )
        self._model_combo.clear()
        for name in items:
            self._model_combo.addItem(name, userData=str(root / "models" / name / "model.keras"))

    def _on_browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select model.keras", "", "Keras Model (*.keras)"
        )
        if path:
            self._model_combo.insertItem(0, Path(path).parent.name, userData=path)
            self._model_combo.setCurrentIndex(0)

    def _on_load(self) -> None:
        path = self._model_combo.currentData()
        if not path or not Path(path).exists():
            QMessageBox.warning(self, "Not Found", f"Model file not found:\n{path}")
            return

        # Stop any previously running bridge cleanly
        if self._bridge is not None:
            self._bridge.stop()
            self._bridge = None

        self._state = _State.LOADING
        self._model_status_lbl.setText("Loading model in WSL2 (warm-up takes ~15 s)…")
        self._load_btn.setEnabled(False)

        root = Path(__file__).resolve().parents[2]
        self._loader = _BridgeLoader(Path(path), root)
        self._loader.ready.connect(self._on_model_loaded)
        self._loader.failed.connect(self._on_model_failed)
        self._loader.start()

    def _on_model_loaded(self, bridge, meta: dict) -> None:
        self._bridge = bridge
        self._meta   = meta
        self._state  = _State.READY
        bridge.on_error = lambda msg: self._sig_bridge_error.emit(msg)
        self._stderr_idx = 0
        self._dbg(f"Bridge READY — room={meta.get('room','?')} n_sub={meta.get('n_sub','?')} acc={meta.get('val_accuracy','?')}")

        n_sub   = meta.get("n_sub", 64)
        room    = meta.get("room", "?")
        acc     = meta.get("val_accuracy", 0)
        trained = meta.get("trained_at", "")

        self._model_status_lbl.setText(
            f"Loaded: {room}  (acc {acc:.1%}, {trained})"
        )
        self._model_status_lbl.setStyleSheet("color:#27AE60; font-weight:bold;")
        self._load_btn.setEnabled(True)

        # initialise preprocessing with correct n_sub
        from backend.preprocessing.butterworth_filter import PreprocessingPipeline
        from backend.preprocessing.feature_extractor import FeatureExtractor
        self._pipeline  = PreprocessingPipeline()
        self._extractor = FeatureExtractor()

        self._amp_buf   = collections.deque(maxlen=max(500, self._extractor.win_size * 2))
        self._phase_buf = collections.deque(maxlen=max(500, self._extractor.win_size * 2))

        n_classes   = meta.get("n_classes", 4)
        class_names = meta.get("class_names", CLASS_NAMES[:n_classes])
        self._conf_bars.reset()   # clear bars; labels already match (4 classes)

        self._live_start_btn.setEnabled(True)
        self._test_start_btn.setEnabled(True)

    def _on_model_failed(self, err: str) -> None:
        self._state = _State.IDLE
        self._model_status_lbl.setText(f"Failed: {err}")
        self._model_status_lbl.setStyleSheet("color:#E74C3C;")
        self._load_btn.setEnabled(True)
        self._dbg(f"Bridge FAILED: {err}")
        QMessageBox.critical(self, "Load Failed", err)

    def _on_bridge_crashed(self, msg: str) -> None:
        self._infer_timer.stop()
        self._test_tick_timer.stop()
        self._bridge = None
        self._state  = _State.IDLE
        self._live_start_btn.setEnabled(False)
        self._live_stop_btn.setEnabled(False)
        self._test_start_btn.setEnabled(False)
        self._load_btn.setEnabled(True)
        self._model_status_lbl.setText("Bridge crashed — reload model")
        self._model_status_lbl.setStyleSheet("color:#E74C3C;")
        QMessageBox.critical(self, "Inference Error", f"WSL2 worker crashed:\n{msg}")

    # ── live inference ────────────────────────────────────────────────────────

    def _on_live_start(self) -> None:
        if self._bridge is None:
            QMessageBox.warning(self, "No Model", "Load a model first.")
            return
        if not self._mw.serial_reader:
            QMessageBox.warning(self, "Not Connected", "Connect to ESP32 first.")
            return
        self._state = _State.LIVE
        self._live_start_btn.setEnabled(False)
        self._live_stop_btn.setEnabled(True)
        self._test_start_btn.setEnabled(False)
        self._infer_timer.start()

    def _on_live_stop(self) -> None:
        self._infer_timer.stop()
        self._state = _State.READY
        self._live_start_btn.setEnabled(True)
        self._live_stop_btn.setEnabled(False)
        self._test_start_btn.setEnabled(True)
        self._conf_bars.reset()
        self._buf_status_lbl.setText("")

    # ── test session ──────────────────────────────────────────────────────────

    def _on_test_start(self) -> None:
        if not self._mw.serial_reader:
            QMessageBox.warning(self, "Not Connected", "Connect to ESP32 first.")
            return
        cls_id   = self._expect_group.checkedId()
        cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"Class {cls_id}"
        self._test_expected_cls = cls_id
        self._test_duration     = self._test_dur_spin.value()
        self._test_log          = []
        self._state             = _State.TEST_PRE
        self._test_stack.setCurrentIndex(1)
        self._test_countdown.start(
            PRE_TIMER_SECS,
            f"Prepare: have  {cls_name}  in the room.\nTest starts in:",
            show_cancel=True,
            accent_color="#E67E22",
        )

    def _on_test_countdown_done(self) -> None:
        if self._state == _State.TEST_PRE:
            self._begin_test_run()
        elif self._state == _State.TEST_POST:
            self._finish_test()

    def _begin_test_run(self) -> None:
        self._state        = _State.TEST_RUN
        self._test_elapsed = 0
        self._test_log     = []
        self._test_stack.setCurrentIndex(2)
        expected_name = CLASS_NAMES[self._test_expected_cls] if self._test_expected_cls < len(CLASS_NAMES) else "?"
        self._test_status_lbl.setText(f"Testing  '{expected_name}'…")
        self._test_time_lbl.setText(f"00:00 / {self._fmt(self._test_duration)}")
        self._infer_timer.start()
        self._test_tick_timer.start()

    def _test_tick(self) -> None:
        self._test_elapsed += 1
        self._test_time_lbl.setText(
            f"{self._fmt(self._test_elapsed)} / {self._fmt(self._test_duration)}"
        )
        if self._test_elapsed >= self._test_duration:
            self._test_tick_timer.stop()
            self._infer_timer.stop()
            self._state = _State.TEST_POST
            self._test_stack.setCurrentIndex(1)
            self._test_countdown.start(
                POST_TIMER_SECS,
                "Test session ending…",
                show_cancel=False,
                accent_color="#E67E22",
            )

    def _finish_test(self) -> None:
        self._state = _State.READY
        self._test_stack.setCurrentIndex(0)
        self._conf_bars.reset()

        if not self._test_log:
            QMessageBox.information(self, "Test Complete", "No predictions were logged.")
            return

        log       = np.array(self._test_log)
        expected  = self._test_expected_cls
        correct   = int((log == expected).sum())
        total     = len(log)
        accuracy  = correct / total

        counts    = {i: int((log == i).sum()) for i in range(len(CLASS_NAMES))}
        counts_str = "\n".join(
            f"  {CLASS_NAMES[i]}: {v} ({v/total:.0%})"
            for i, v in counts.items() if v > 0
        )

        expected_name = CLASS_NAMES[expected] if expected < len(CLASS_NAMES) else str(expected)
        QMessageBox.information(
            self, "Test Session Results",
            f"Expected class:  {expected_name}\n"
            f"Total predictions:  {total}\n"
            f"Correct:  {correct}  ({accuracy:.1%})\n\n"
            f"Prediction distribution:\n{counts_str}"
        )

    def _on_test_cancel(self) -> None:
        self._infer_timer.stop()
        self._test_tick_timer.stop()
        self._test_countdown.stop()
        self._state = _State.READY
        self._test_stack.setCurrentIndex(0)
        self._conf_bars.reset()

    # ── core inference ────────────────────────────────────────────────────────

    def _run_inference(self) -> None:
        if self._bridge is None or not self._bridge.is_ready \
                or self._pipeline is None or self._extractor is None:
            self._dbg(
                f"SKIP: bridge={self._bridge is not None} "
                f"ready={self._bridge.is_ready if self._bridge else 'N/A'} "
                f"pipeline={self._pipeline is not None}"
            )
            return
        have = len(self._amp_buf)
        need = self._extractor.win_size
        if have < need:
            self._buf_status_lbl.setText(f"Buffering…  {have} / {need} samples")
            self._dbg(f"BUFFERING {have}/{need}")
            return
        self._buf_status_lbl.setText("")

        try:
            amp_arr   = np.array(self._amp_buf,  dtype=np.float32)
            phase_arr = np.array(self._phase_buf, dtype=np.float32)

            win     = self._extractor.win_size
            amp_w   = amp_arr[-win:]
            phase_w = phase_arr[-win:]

            self._dbg(f"amp_w={amp_w.shape} phase_w={phase_w.shape}")

            amp_f, phase_f = self._pipeline.process(
                np.concatenate([amp_w, phase_w], axis=1)
            )

            self._dbg(f"amp_f={amp_f.shape} → extracting features…")

            x = self._extractor.realtime_window(amp_f, phase_f)
            if x is None:
                self._dbg("realtime_window returned None")
                return

            self._dbg(f"x={x.shape} → sending to WSL2…")

            probs = self._bridge.predict(x, timeout=1.0)
            if probs is None:
                self._predict_miss += 1
                self._dbg(f"predict() timeout #{self._predict_miss}")
                if self._predict_miss >= 3:
                    self._buf_status_lbl.setText("⚠ No response from WSL2 worker")
                return
            self._predict_miss = 0
            self._buf_status_lbl.setText("")
            pred = int(np.argmax(probs))
            labels = ["Vacant", "1 Person", "2 Persons", "3 Persons"]
            self._dbg(
                f"→ {labels[pred]}  "
                + "  ".join(f"{labels[i]}:{probs[i]:.0%}" for i in range(len(probs)))
            )

            self._conf_bars.update_probs(probs)

            if self._state == _State.TEST_RUN:
                self._test_log.append(pred)

        except Exception as exc:
            import traceback
            self._dbg(f"EXCEPTION: {traceback.format_exc()}")
            self._infer_timer.stop()
            self._live_start_btn.setEnabled(True)
            self._live_stop_btn.setEnabled(False)
            self._state = _State.READY
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Inference Error", str(exc))

    # ── data feed (called by main window data timer) ──────────────────────────

    def push_csi(self, amp: np.ndarray, phase: np.ndarray) -> None:
        self.csi_plot.push(amp)

        # Normalise length so np.array(self._amp_buf) never gets
        # inhomogeneous shapes from variable-length startup frames.
        amp   = np.asarray(amp,   dtype=np.float32).ravel()
        phase = np.asarray(phase, dtype=np.float32).ravel()
        if self._amp_buf:
            n = len(self._amp_buf[0])
            amp   = amp[:n]   if len(amp)   > n else np.pad(amp,   (0, max(0, n - len(amp))))
            phase = phase[:n] if len(phase) > n else np.pad(phase, (0, max(0, n - len(phase))))
        self._amp_buf.append(amp)
        self._phase_buf.append(phase)

    # ── helpers ───────────────────────────────────────────────────────────────

    def _poll_wsl2_stderr(self) -> None:
        """Forward new WSL2 worker stderr lines into the debug log."""
        if self._bridge is None:
            return
        lines = self._bridge._stderr_lines
        while self._stderr_idx < len(lines):
            line = lines[self._stderr_idx]
            self._stderr_idx += 1
            if line.strip():
                self._dbg(f"[WSL2] {line}")

    def _dbg(self, msg: str) -> None:
        """Append a timestamped line to the debug log panel and print it."""
        import time
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        try:
            print(line, flush=True)
        except (UnicodeEncodeError, UnicodeDecodeError):
            print(line.encode("ascii", "replace").decode("ascii"), flush=True)
        self._debug_log.appendPlainText(line)

    @staticmethod
    def _fmt(seconds: int) -> str:
        return f"{seconds // 60:02d}:{seconds % 60:02d}"
