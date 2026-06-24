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
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable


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
            ["wsl", "-e", "bash", "-c", bash_cmd],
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

        while self._running:
            time.sleep(self._poll_interval)

            # ── read JSON ──────────────────────────────────────────────────────
            try:
                with open(progress_path) as f:
                    payload = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                continue

            status = payload.get("status", "")

            # ── fire on_progress for each new epoch ───────────────────────────
            epoch = payload.get("epoch", 0)
            if epoch > last_epoch and self.on_progress:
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
                err = payload.get("error", "Unknown error")
                if self.on_error:
                    self.on_error(err)
                break

            # ── subprocess died unexpectedly ──────────────────────────────────
            if self._proc and self._proc.poll() is not None:
                ret = self._proc.returncode
                if ret != 0 and status not in ("done", "error"):
                    self._running = False
                    msg = f"WSL2 process exited with code {ret}"
                    if self.on_error:
                        self.on_error(msg)
                break
