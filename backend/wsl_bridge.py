"""
WSL2 training bridge — Windows side.

Responsibilities:
    1. Convert the Windows project path to its WSL2 mount equivalent
       (e.g. C:\\projects\\wifi_pre  →  /mnt/c/projects/wifi_pre)
    2. Spawn `wsl -e bash -c "cd ... && python3 backend/model/trainer.py ..."``
       as a non-blocking subprocess
    3. Poll progress/training_progress.json once per second in a background
       thread and call registered callbacks so the GUI can update live
    4. Provide stop() to terminate the subprocess if the user cancels

The JSON file is written atomically by trainer.py (write-then-rename) so
the GUI never reads a partial file.

Progress payload keys (see trainer.py for the full schema):
    status          : "starting" | "running" | "done" | "error"
    epoch / total_epochs
    train_loss / val_loss / train_accuracy / val_accuracy
    lr
    history         : dict of lists (full per-epoch curves)
    final_metrics   : filled when status == "done"
    error           : filled when status == "error"
"""

from __future__ import annotations

import json
import struct
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np


class WSLBridge:
    """
    Parameters
    ----------
    project_root : Path or str
        Absolute Windows path to the project root (contains datasets/, models/).
    poll_interval : float
        Seconds between progress JSON polls (default 1.0).
    """

    def __init__(
        self,
        project_root:  Path | str,
        poll_interval: float = 1.0,
    ) -> None:
        self._root         = Path(project_root)
        self._poll_interval = poll_interval
        self._proc: subprocess.Popen | None = None
        self._poll_thread: threading.Thread | None = None
        self._running      = False

        # callbacks set by GUI
        self.on_progress: Callable[[dict], None] | None = None
        self.on_complete: Callable[[dict], None] | None = None
        self.on_error:    Callable[[str],  None] | None = None

    # ── public ────────────────────────────────────────────────────────────────

    def start_training(
        self,
        room:           str,
        epochs:         int   = 150,
        batch_size:     int   = 32,
        target_lr:      float = 1e-3,
        weight_decay:   float = 1e-4,
        augment_factor: int   = 3,
        warmup_epochs:  int   = 5,
        patience:       int   = 15,
    ) -> None:
        """
        Spawn the WSL2 training subprocess and start the progress poller.
        Raises RuntimeError if a training run is already in progress.
        """
        if self._running:
            raise RuntimeError("A training run is already active — call stop() first")

        wsl_path = self._to_wsl_path(self._root)

        cmd_parts = [
            f"cd {wsl_path}",
            "&&",
            "python3 backend/model/trainer.py",
            f"--room {room}",
            f"--epochs {epochs}",
            f"--batch_size {batch_size}",
            f"--target_lr {target_lr}",
            f"--weight_decay {weight_decay}",
            f"--augment_factor {augment_factor}",
            f"--warmup_epochs {warmup_epochs}",
            f"--patience {patience}",
        ]
        bash_cmd = " ".join(cmd_parts)

        # Reset the progress file before spawning so the poller does not
        # read stale data from a previous run.
        self._reset_progress()

        self._proc = subprocess.Popen(
            ["wsl", "-d", "Ubuntu-22.04", "bash", "-c", bash_cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        self._running     = True
        self._poll_thread = threading.Thread(
            target=self._poll_loop, daemon=True, name="wsl-poll"
        )
        self._poll_thread.start()

    def stop(self) -> None:
        """Terminate the training subprocess (user cancelled)."""
        self._running = False
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()

    @property
    def is_running(self) -> bool:
        return self._running

    # ── internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _to_wsl_path(win_path: Path) -> str:
        """
        Convert a Windows absolute path to its WSL2 /mnt/<drive>/... equivalent.

        e.g.  C:\\projects\\wifi_pre  →  /mnt/c/projects/wifi_pre
        """
        parts = win_path.parts                  # ('C:\\', 'projects', 'wifi_pre')
        drive = parts[0].rstrip("\\:/").lower() # 'c'
        rest  = "/".join(parts[1:])             # 'projects/wifi_pre'
        return f"/mnt/{drive}/{rest}"

    def _progress_path(self) -> Path:
        return self._root / "progress" / "training_progress.json"

    def _reset_progress(self) -> None:
        p = self._progress_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "status": "starting", "epoch": 0, "total_epochs": 0,
            "train_loss": 0, "val_loss": 0,
            "train_accuracy": 0, "val_accuracy": 0,
            "lr": 0, "history": {}, "final_metrics": None, "error": None,
        }
        with open(p, "w") as f:
            json.dump(payload, f)

    def _poll_loop(self) -> None:
        """Background thread: polls progress JSON and fires callbacks."""
        progress_path = self._progress_path()
        last_epoch    = -1
        stdout_lines: list[str] = []

        # Drain stdout in a side-thread so the pipe never blocks and we
        # always have real output available when the process dies.
        def _read_stdout() -> None:
            if self._proc and self._proc.stdout:
                for line in self._proc.stdout:
                    stdout_lines.append(line.rstrip())

        reader = threading.Thread(target=_read_stdout, daemon=True, name="wsl-stdout")
        reader.start()

        while self._running:
            time.sleep(self._poll_interval)

            # ── read JSON ──────────────────────────────────────────────────────
            try:
                with open(progress_path) as f:
                    payload = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                payload = {}

            status = payload.get("status", "")

            # ── fire on_progress for each new epoch ───────────────────────────
            epoch = payload.get("epoch", 0)
            if epoch > last_epoch and self.on_progress and status == "running":
                last_epoch = epoch
                self.on_progress(payload)

            # ── terminal states ───────────────────────────────────────────────
            if status == "done":
                self._running = False
                if self.on_complete:
                    self.on_complete(payload)
                break

            if status == "error":
                self._running = False
                err = payload.get("error") or "Unknown trainer error"
                if self.on_error:
                    self.on_error(err)
                break

            # ── subprocess died unexpectedly ──────────────────────────────────
            if self._proc and self._proc.poll() is not None:
                ret = self._proc.returncode
                if ret != 0 and status not in ("done", "error"):
                    self._running = False
                    reader.join(timeout=2)          # flush remaining stdout
                    msg = self._extract_error(stdout_lines, ret)
                    if self.on_error:
                        self.on_error(msg)
                break

    @staticmethod
    def _extract_error(lines: list[str], returncode: int) -> str:
        """Pull the most meaningful error line from captured stdout."""
        # Priority 1: [trainer] ERROR: <message on same line>
        for line in lines:
            if "[trainer] ERROR" in line:
                msg = line.split("[trainer] ERROR", 1)[-1].strip().lstrip(":").strip()
                if msg:
                    return msg
                break   # marker found but inline message empty — fall through

        # Priority 2: Python exception type on its own line
        for line in reversed(lines):
            stripped = line.strip()
            if stripped and ("Error:" in stripped or "Exception:" in stripped):
                return stripped

        # Priority 3: last non-empty non-TF-noise line
        tf_prefixes = ("2026", "I tensorflow", "W tensorflow", "E tensorflow", "TF-TRT")
        for line in reversed(lines):
            stripped = line.strip()
            if stripped and not any(stripped.startswith(p) for p in tf_prefixes):
                return stripped

        return f"WSL2 process exited with code {returncode}"


# ── inference bridge ───────────────────────────────────────────────────────────


class InferenceWSLBridge:
    """
    Manages a persistent WSL2 subprocess running backend/inference_worker.py.

    Windows side does preprocessing (numpy/scipy); this bridge sends the
    feature tensor over stdin and receives class probabilities over stdout
    using a simple binary framing protocol.

    Usage
    -----
        bridge = InferenceWSLBridge(project_root)
        bridge.on_ready = lambda: ...
        bridge.on_error = lambda msg: ...
        bridge.start(model_path)          # async — fires on_ready when ready
        probs = bridge.predict(x)         # blocks max 400 ms
        bridge.stop()
    """

    def __init__(self, project_root: "Path | str") -> None:
        self._root = Path(project_root)
        self._proc: "subprocess.Popen | None" = None
        self._reader_thread: "threading.Thread | None" = None
        self._stderr_thread: "threading.Thread | None" = None
        self._spawn_thread:  "threading.Thread | None" = None
        self._running = False
        self._ready   = False

        self._req_lock    = threading.Lock()
        self._resp_event  = threading.Event()
        self._resp_data:  "bytes | None" = None
        self._stderr_lines: list = []

        self.on_ready: "Callable[[], None] | None" = None
        self.on_error: "Callable[[str], None] | None" = None

    # ── public ────────────────────────────────────────────────────────────────

    def start(self, model_path: "Path | str") -> None:
        """Spawn WSL2 worker asynchronously. Fires on_ready or on_error when done."""
        if self._running:
            raise RuntimeError("Bridge already running — call stop() first")
        self._spawn_thread = threading.Thread(
            target=self._spawn,
            args=(Path(model_path),),
            daemon=True,
            name="infer-spawn",
        )
        self._spawn_thread.start()

    def predict(self, x: "np.ndarray", timeout: float = 0.4) -> "np.ndarray | None":
        """
        Send feature tensor, block for response.
        Returns None on timeout, process death, or bridge not ready.
        """
        if not self._ready or self._proc is None:
            return None
        with self._req_lock:
            if not self._ready or self._proc is None:
                return None
            try:
                raw = x.astype(np.float32).tobytes()
                hdr = struct.pack(">I", len(raw))
                self._resp_event.clear()
                self._resp_data = None
                self._proc.stdin.write(hdr + raw)
                self._proc.stdin.flush()
            except OSError:
                return None
            if not self._resp_event.wait(timeout=timeout):
                return None
            data = self._resp_data
            if data is None:
                return None
            return np.frombuffer(data, dtype=np.float32).copy()

    def stop(self) -> None:
        """Signal clean shutdown to the WSL2 worker and wait for it to exit."""
        self._running = False
        self._ready   = False
        if self._proc is not None:
            try:
                self._proc.stdin.close()
                self._proc.wait(timeout=3)
            except (subprocess.TimeoutExpired, OSError):
                try:
                    self._proc.kill()
                except OSError:
                    pass
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=2)

    @property
    def is_ready(self) -> bool:
        return self._ready

    # ── internal ──────────────────────────────────────────────────────────────

    def _spawn(self, model_path: "Path") -> None:
        """Daemon thread: spawn subprocess, wait for READY, start reader loop."""
        wsl_model = WSLBridge._to_wsl_path(model_path)
        wsl_root  = WSLBridge._to_wsl_path(self._root)
        bash_cmd  = (
            f"cd {wsl_root} && "
            f"python3 backend/inference_worker.py --model_path {wsl_model}"
        )
        try:
            self._proc = subprocess.Popen(
                ["wsl", "-d", "Ubuntu-22.04", "bash", "-c", bash_cmd],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except Exception as exc:
            if self.on_error:
                self.on_error(f"Failed to spawn WSL2 process: {exc}")
            return

        self._running = True

        # Drain stderr in a background thread so it never blocks the READY-wait
        # loop and we always have the real error text when the process dies.
        def _drain_stderr() -> None:
            try:
                for line in self._proc.stderr:
                    self._stderr_lines.append(line.decode(errors="replace").rstrip())
            except OSError:
                pass

        self._stderr_thread = threading.Thread(
            target=_drain_stderr, daemon=True, name="infer-stderr"
        )
        self._stderr_thread.start()

        # Wait for READY sentinel (up to 45 s — TF warm-up predict adds ~5-10 s)
        deadline = time.time() + 45
        buf = b""
        ready_seen = False
        while time.time() < deadline:
            if self._proc.poll() is not None:
                break
            try:
                chunk = self._proc.stdout.read(1)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            if b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if line.strip() == b"READY":
                    ready_seen = True
                    break

        if not ready_seen:
            self._running = False
            self._stderr_thread.join(timeout=3)   # let drain finish
            msg = (
                "\n".join(self._stderr_lines[-20:]).strip()
                or "WSL2 worker did not become ready within 45 s"
            )
            if self.on_error:
                self.on_error(msg)
            return

        self._ready = True

        # Start background reader for response frames
        self._reader_thread = threading.Thread(
            target=self._reader_loop, daemon=True, name="infer-reader"
        )
        self._reader_thread.start()

        if self.on_ready:
            self.on_ready()

    def _reader_loop(self) -> None:
        """Daemon thread: read response frames from proc.stdout and signal predict()."""
        stdout = self._proc.stdout
        while self._running:
            try:
                hdr = stdout.read(4)
            except OSError:
                break
            if len(hdr) < 4:
                break   # EOF — process died
            n = struct.unpack(">I", hdr)[0]
            data = b""
            while len(data) < n:
                try:
                    chunk = stdout.read(n - len(data))
                except OSError:
                    chunk = b""
                if not chunk:
                    break
                data += chunk
            if len(data) < n:
                break   # truncated — process died

            self._resp_data = data
            self._resp_event.set()

        # Process died unexpectedly
        if self._running:
            self._running = False
            self._ready   = False
            if self.on_error:
                last_err = next(
                    (l for l in reversed(self._stderr_lines) if l.strip()), ""
                )
                msg = (
                    f"WSL2 inference process died: {last_err}"
                    if last_err else "WSL2 inference process died unexpectedly"
                )
                self.on_error(msg)
