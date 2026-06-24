"""
UDP trigger packet sender.

Sends a small UDP datagram to the ESP32 at a fixed rate (default 100 Hz).
Each received UDP frame causes the ESP32 WiFi driver to fire the CSI callback,
giving us a controlled ~100 Hz CSI sampling rate.
"""

import socket
import threading
import time


class PacketSender:
    _PAYLOAD = b"CSI_TRIGGER"

    def __init__(self, esp32_ip: str, port: int = 12345, rate_hz: int = 100):
        self._addr     = (esp32_ip, port)
        self._interval = 1.0 / rate_hz
        self._running  = False
        self._thread: threading.Thread | None = None
        self._sock     = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.settimeout(0.5)

    # ── public ────────────────────────────────────────────────────────────────

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True, name="pkt-sender")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        try:
            self._sock.close()
        except OSError:
            pass

    @property
    def target_ip(self) -> str:
        return self._addr[0]

    # ── internal ──────────────────────────────────────────────────────────────

    def _loop(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            while self._running:
                t0 = time.perf_counter()
                try:
                    sock.sendto(self._PAYLOAD, self._addr)
                except OSError:
                    break
                # sleep for the remainder of the interval
                elapsed = time.perf_counter() - t0
                remaining = self._interval - elapsed
                if remaining > 0:
                    time.sleep(remaining)
        finally:
            sock.close()
