"""
Real-time CSI visualisation widget — two stacked panels.

Top panel  — Amplitude waterfall (ImageItem)
    A rolling heatmap: rows = time (newest at bottom), columns = subcarrier.
    Color encodes amplitude magnitude using the 'viridis' colormap.
    Shows the last HISTORY_LEN samples (~3 seconds at 100 Hz).
    Motion appears as bright streaks sweeping across subcarrier columns.

Bottom panel — Variance per subcarrier (BarGraphItem)
    Computed over the last VARIANCE_WIN samples (2 seconds).
    Immediately shows which subcarriers are "active" — higher bars = more
    movement on that subcarrier.  Empty room → flat, low bars.

Update rate is capped at PLOT_HZ (10 Hz) to keep the UI responsive even
at 100 Hz CSI input rate.  New samples are buffered between redraws.
"""

from __future__ import annotations

import collections
from typing import Deque

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QSizePolicy, QVBoxLayout, QWidget


class CSILivePlot(QWidget):
    HISTORY_LEN  = 150    # samples shown in waterfall
    VARIANCE_WIN = 200    # samples used for variance computation
    PLOT_HZ      = 10     # GUI refresh rate

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # Rolling amplitude buffer  [N, n_sub]
        self._amp_buf: Deque[np.ndarray] = collections.deque(maxlen=self.HISTORY_LEN)
        # Longer buffer for variance
        self._var_buf: Deque[np.ndarray] = collections.deque(maxlen=self.VARIANCE_WIN)

        self._n_sub     = 64
        self._new_data  = False   # dirty flag — skip redraw if nothing arrived

        self._build_ui()

        self._timer = QTimer(self)
        self._timer.setInterval(1000 // self.PLOT_HZ)
        self._timer.timeout.connect(self._redraw)

    # ── public ────────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._timer.start()

    def stop(self) -> None:
        self._timer.stop()

    def push(self, amp: np.ndarray) -> None:
        """
        Accept one new amplitude sample [n_sub].
        Thread-safe: deque.append is atomic under the GIL.
        """
        amp = np.asarray(amp, dtype=np.float32).ravel()

        # Normalise to consistent length — ESP32 mixes LLTF/HTLTF frame
        # sizes during startup, causing inhomogeneous arrays in the deque.
        if self._amp_buf:
            expected = len(self._amp_buf[0])
            if len(amp) > expected:
                amp = amp[:expected]
            elif len(amp) < expected:
                amp = np.pad(amp, (0, expected - len(amp)))

        self._n_sub = len(amp)
        self._amp_buf.append(amp)
        self._var_buf.append(amp)
        self._new_data = True

    def clear(self) -> None:
        self._amp_buf.clear()
        self._var_buf.clear()
        self._new_data = True

    # ── internal — UI construction ────────────────────────────────────────────

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # ── Waterfall ─────────────────────────────────────────────────────────
        wf_widget = pg.PlotWidget()
        wf_widget.setTitle("Amplitude Waterfall  (newest ↓)")
        wf_widget.setLabel("left",   "Time  (samples, newest at bottom)")
        wf_widget.setLabel("bottom", "Subcarrier Index")
        wf_widget.getPlotItem().setMouseEnabled(x=False, y=False)
        wf_widget.getPlotItem().hideButtons()

        self._wf_img = pg.ImageItem(axisOrder="row-major")
        wf_widget.addItem(self._wf_img)

        cmap = pg.colormap.get("viridis")
        self._wf_bar = pg.ColorBarItem(colorMap=cmap, label="Amplitude")
        self._wf_bar.setImageItem(self._wf_img, insert_in=wf_widget.getPlotItem())

        # ── Variance bars ──────────────────────────────────────────────────────
        var_widget = pg.PlotWidget()
        var_widget.setTitle("Amplitude Variance per Subcarrier  (last 2 s)")
        var_widget.setLabel("left",   "Variance")
        var_widget.setLabel("bottom", "Subcarrier Index")
        var_widget.getPlotItem().setMouseEnabled(x=False, y=False)
        var_widget.getPlotItem().hideButtons()
        var_widget.setYRange(0, 1)   # autoscales on first data

        self._var_bars = pg.BarGraphItem(
            x=np.arange(self._n_sub),
            height=np.zeros(self._n_sub),
            width=0.8,
            brush=pg.mkBrush(46, 204, 113, 200),
        )
        var_widget.addItem(self._var_bars)

        layout.addWidget(wf_widget,  stretch=3)
        layout.addWidget(var_widget, stretch=1)

    # ── internal — drawing ────────────────────────────────────────────────────

    def _redraw(self) -> None:
        if not self._new_data or len(self._amp_buf) < 2:
            return
        self._new_data = False

        # ── waterfall ─────────────────────────────────────────────────────────
        n = len(self._amp_buf[0])
        mat = np.array([a[:n] for a in self._amp_buf], dtype=np.float32)
        self._wf_img.setImage(mat, autoLevels=True)

        # ── variance bars ──────────────────────────────────────────────────────
        var_mat = np.array([a[:n] for a in self._var_buf], dtype=np.float32)
        var     = np.var(var_mat, axis=0)                  # [n_sub]
        n       = len(var)

        self._var_bars.setOpts(
            x=np.arange(n),
            height=var,
            width=0.8,
        )
