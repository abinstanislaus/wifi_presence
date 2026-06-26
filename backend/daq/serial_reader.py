"""
ESP32 serial reader.

Reads the CSV stream produced by csi_capture.ino, parses each line into
(amplitude[N], phase[N]) arrays, and feeds them into:
  - a thread-safe queue  → GUI live plot
  - a deque ring buffer  → preprocessing pipeline
  - a recording buffer   → dataset capture (when recording is active)

Serial line format from ESP32:
    timestamp_ms,r0,i0,r1,i1,...,rN,iN

Status line prefixes:
    IP:<addr>     → ESP32 obtained DHCP address; triggers UDP sender
    INIT:<msg>    → informational, passed to on_status callback
    READY:<msg>   → CSI is active
    ERROR:<msg>   → hardware/WiFi error
"""

from __future__ import annotations

import queue
import threading
from collections import deque
from typing import Callable

import numpy as np
import serial

from .packet_sender import PacketSender


class SerialReader:
    """
    Threaded serial reader.  Call start() once; stop() to clean up.

    Public attributes
    -----------------
    data_queue : queue.Queue
        Each item is (timestamp_ms: int, amp: np.ndarray, phase: np.ndarray).
        amp and phase have shape [N_subcarriers].  Non-blocking put — old
        items are dropped if the queue is full.

    raw_buffer : collections.deque
        Ring buffer of np.ndarray [2*N_subcarriers] = [amp | phase].
        Use this for the preprocessing pipeline.

    n_subcarriers : int
        Set after the first valid CSI line is parsed.

    Callbacks (set before calling start)
    -------------------------------------
    on_ip_received  : Callable[[str], None]
    on_status       : Callable[[str], None]
    on_first_sample : Callable[[int], None]   — called once with n_subcarriers
    """

    def __init__(
        self,
        port: str,
        baud: int = 921600,
        queue_maxsize: int = 2000,
        buffer_size: int = 5000,
    ) -> None:
        self.port   = port
        self.baud   = baud

        self.data_queue: queue.Queue    = queue.Queue(maxsize=queue_maxsize)
        self.raw_buffer: deque          = deque(maxlen=buffer_size)

        self.n_subcarriers: int         = 0

        # callbacks
        self.on_ip_received:  Callable[[str], None] | None = None
        self.on_status:       Callable[[str], None] | None = None
        self.on_first_sample: Callable[[int], None] | None = None

        # internals
        self._ser: serial.Serial | None         = None
        self._thread: threading.Thread | None   = None
        self._running                           = False
        self._packet_sender: PacketSender | None = None

        self._recording        = False
        self._record_lock      = threading.Lock()
        self._record_buf: list = []

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._ser     = serial.Serial(self.port, self.baud, timeout=1.0)
        self._running = True
        self._thread  = threading.Thread(
            target=self._read_loop, daemon=True, name="serial-reader"
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._packet_sender:
            self._packet_sender.stop()
        try:
            if self._ser and self._ser.is_open:
                self._ser.close()
        except serial.SerialException:
            pass

    # ── recording API (called from GUI thread) ────────────────────────────────

    def start_recording(self) -> None:
        with self._record_lock:
            self._record_buf = []
            self._recording  = True

    def stop_recording(self) -> np.ndarray:
        """
        Stop recording and return the captured data.

        Returns
        -------
        np.ndarray, shape [N_samples, 2 * n_subcarriers]
            First half of columns = amplitude, second half = phase.
            Returns empty array if nothing was recorded.
        """
        with self._record_lock:
            self._recording = False
            data = np.array(self._record_buf, dtype=np.float32) if self._record_buf else np.empty((0,))
            self._record_buf = []
        return data

    @property
    def recording(self) -> bool:
        return self._recording

    # ── internal ──────────────────────────────────────────────────────────────

    def _parse_csi_line(self, line: str):
        """
        Parse a CSI CSV line.

        Returns (timestamp_ms, amp, phase) or None on parse failure.
        amp and phase are np.ndarray[float32] of shape [n_pairs].
        """
        parts = line.split(",")
        if len(parts) < 3:
            return None
        try:
            ts     = int(parts[0])
            values = list(map(float, parts[1:]))
        except ValueError:
            return None

        n_pairs = len(values) // 2
        if n_pairs < 2:
            return None

        real  = np.array(values[0:2*n_pairs:2], dtype=np.float64)   # [r0, r1, ...]
        imag  = np.array(values[1:2*n_pairs:2], dtype=np.float64)   # [i0, i1, ...]

        amp   = np.sqrt(real ** 2 + imag ** 2).astype(np.float32)
        phase = np.arctan2(imag, real).astype(np.float32)

        return ts, amp, phase

    def _read_loop(self) -> None:
        first_sample = True

        while self._running:
            try:
                raw = self._ser.readline()
            except serial.SerialException:
                break

            if not raw:
                continue

            line = raw.decode("ascii", errors="ignore").strip()
            if not line:
                continue

            # ── status / control lines ────────────────────────────────────────
            if line.startswith("IP:"):
                ip = line[3:].strip()
                self._packet_sender = PacketSender(ip)
                self._packet_sender.start()
                if self.on_ip_received:
                    self.on_ip_received(ip)
                continue

            if line.startswith(("INIT:", "READY:", "ERROR:")):
                if self.on_status:
                    self.on_status(line)
                continue

            # ── CSI data line ─────────────────────────────────────────────────
            result = self._parse_csi_line(line)
            if result is None:
                continue

            ts, amp, phase = result

            # notify on first valid sample so GUI knows subcarrier count
            if first_sample:
                self.n_subcarriers = len(amp)
                first_sample = False
                if self.on_first_sample:
                    self.on_first_sample(self.n_subcarriers)

            # push to GUI queue (drop oldest if full — live plot can skip frames)
            sample_tuple = (ts, amp, phase)
            if self.data_queue.full():
                try:
                    self.data_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self.data_queue.put_nowait(sample_tuple)
            except queue.Full:
                pass

            # push raw [amp|phase] concatenation to ring buffer
            combined = np.concatenate([amp, phase])
            self.raw_buffer.append(combined)

            # append to recording buffer if active
            if self._recording:
                with self._record_lock:
                    if self._recording:
                        self._record_buf.append(combined)
