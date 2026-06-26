"""
Inference worker — runs inside WSL2.

Loaded by InferenceWSLBridge (Windows side) via:
    wsl -d Ubuntu-22.04 bash -c "python3 backend/inference_worker.py --model_path ..."

Protocol (stdin → stdout, binary pipes):
    Request:  [4B uint32 BE length][float32 numpy bytes]   (feature tensor)
    Response: [4B uint32 BE length][float32 numpy bytes]   (class probabilities)

Startup: writes b"READY\\n" to stdout after model loads.
Shutdown: exits cleanly on stdin EOF.
"""

import os
import sys
import struct
import argparse

# Suppress TF log noise before importing TF
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np


def _read_frame(stream) -> bytes:
    hdr = stream.read(4)
    if len(hdr) < 4:
        return b""
    n = struct.unpack(">I", hdr)[0]
    data = b""
    while len(data) < n:
        chunk = stream.read(n - len(data))
        if not chunk:
            return b""
        data += chunk
    return data


def _write_frame(stream, data: bytes) -> None:
    stream.write(struct.pack(">I", len(data)) + data)
    stream.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    args = parser.parse_args()

    import tensorflow as tf  # noqa: import-outside-toplevel
    model = tf.keras.models.load_model(args.model_path, compile=False)

    # Determine reshape from model input spec: (None, win, n_sub, n_feat)
    ishape = model.input_shape   # e.g. (None, 10, 64, 5)
    win, n_sub, n_feat = ishape[1], ishape[2], ishape[3]

    # Warm up: one dummy predict compiles the TF graph so the first real call
    # takes ~60 ms instead of ~1 s. Without this the 400 ms bridge timeout
    # fires on every first call and permanently desyncs the protocol.
    model.predict(np.zeros((1, win, n_sub, n_feat), dtype=np.float32), verbose=0)

    sys.stdout.buffer.write(b"READY\n")
    sys.stdout.buffer.flush()

    stdin  = sys.stdin.buffer
    stdout = sys.stdout.buffer

    call_n = 0
    while True:
        raw = _read_frame(stdin)
        if not raw:
            break   # stdin closed — clean shutdown

        call_n += 1
        x = np.frombuffer(raw, dtype=np.float32).reshape(1, win, n_sub, n_feat)
        probs = model.predict(x, verbose=0)[0].astype(np.float32)
        _write_frame(stdout, probs.tobytes())
        sys.stderr.write(
            f"[worker] #{call_n} probs={[round(float(p),3) for p in probs]}\n"
        )
        sys.stderr.flush()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.stderr.write(f"[inference_worker] ERROR: {exc}\n")
        sys.stderr.flush()
        sys.exit(1)
