"""
WSL2 training script — runs inside WSL2 for GPU access.

Called by wsl_bridge.py on Windows as:
    wsl -e bash -c "cd /mnt/c/projects/wifi_pre && python3 backend/model/trainer.py
                    --room bedroom --epochs 150 --batch_size 32"

The script:
    1. Loads raw CSI recordings from  datasets/{room}/*.npy
    2. Runs PreprocessingPipeline (Hampel + Butterworth)
    3. Extracts 5-parameter feature tensors
    4. Augments training data (factor=3 by default)
    5. Trains CNN-LSTM with FocalLoss + AdamW + callbacks
    6. Writes progress to  progress/training_progress.json  every epoch
    7. Saves the model to  models/{room}/model.keras
    8. Writes final metrics (confusion matrix, per-class stats) to the
       progress JSON so the Windows GUI can display them

Dataset file convention (written by SerialReader.stop_recording()):
    datasets/{room}/vacant.npy       — shape [N, 2*n_sub]
    datasets/{room}/one_person.npy   — shape [N, 2*n_sub]
    datasets/{room}/two_persons.npy  — shape [N, 2*n_sub]
    datasets/{room}/three_persons.npy— shape [N, 2*n_sub]

Each row is [amp_0..amp_{n_sub-1}, phase_0..phase_{n_sub-1}] (float32),
as returned by SerialReader.stop_recording().
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

# project root is two levels up from this file when running from project root
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from backend.preprocessing.butterworth_filter import PreprocessingPipeline
from backend.preprocessing.feature_extractor import FeatureExtractor
from backend.model.augmentation import augment_dataset
from backend.model.cnn_lstm import build_model, compile_model, make_callbacks
from backend.model.focal_loss import FocalLossWithLabelSmoothing

import tensorflow as tf

# ── class registry ────────────────────────────────────────────────────────────
CLASS_FILES = {
    0: "vacant.npy",
    1: "one_person.npy",
    2: "two_persons.npy",
    3: "three_persons.npy",
}
CLASS_NAMES = ["Vacant", "1 Person", "2 Persons", "3 Persons"]


# ── helpers ───────────────────────────────────────────────────────────────────

def _write_progress(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f)
    tmp.replace(path)   # atomic rename so GUI never reads a partial file


def _load_raw_dataset(room_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Load all class .npy files from room_dir.

    Returns
    -------
    raw : [N_total, 2*n_sub]  float32
    y   : [N_total]            int32  (class index)
    """
    raws, labels = [], []
    for cls_idx, fname in CLASS_FILES.items():
        fpath = room_dir / fname
        if not fpath.exists():
            print(f"[trainer] WARNING: {fpath} not found — skipping class {cls_idx}")
            continue
        data = np.load(fpath).astype(np.float32)
        if data.ndim != 2 or data.shape[0] == 0:
            print(f"[trainer] WARNING: {fpath} is empty — skipping")
            continue
        raws.append(data)
        labels.append(np.full(len(data), cls_idx, dtype=np.int32))
        print(f"[trainer] Loaded {len(data):5d} raw samples for class {CLASS_NAMES[cls_idx]}")

    if not raws:
        raise RuntimeError(f"No valid dataset files found in {room_dir}")

    return np.concatenate(raws, axis=0), np.concatenate(labels, axis=0)


def _preprocess_and_extract(
    raw:       np.ndarray,
    labels_raw: np.ndarray,
    pipeline:  PreprocessingPipeline,
    extractor: FeatureExtractor,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run pipeline + extractor on the raw data block-by-block per class,
    preserving label alignment.

    Returns
    -------
    X : [N_windows, n_sub_wins, n_sub, 5]
    y : [N_windows]  int32
    """
    n_sub = raw.shape[1] // 2
    Xs, ys = [], []

    for cls_idx in range(len(CLASS_FILES)):
        mask = labels_raw == cls_idx
        if not mask.any():
            continue
        raw_cls = raw[mask]                     # [M, 2*n_sub]

        amp, phase = pipeline.process(raw_cls)  # [M, n_sub] each
        X_cls      = extractor.extract_dataset(amp, phase)  # [W, 10, n_sub, 5]

        if len(X_cls) == 0:
            print(f"[trainer] WARNING: Not enough samples for class {cls_idx} after windowing")
            continue

        Xs.append(X_cls)
        ys.append(np.full(len(X_cls), cls_idx, dtype=np.int32))
        print(f"[trainer] Class {CLASS_NAMES[cls_idx]:12s}: {len(X_cls)} windows extracted")

    if not Xs:
        raise RuntimeError("No feature windows could be extracted — record more data")

    return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0)


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Train CNN-LSTM CSI occupancy model")
    parser.add_argument("--room",           required=True,        help="Room name (subfolder of datasets/)")
    parser.add_argument("--epochs",         type=int,   default=150)
    parser.add_argument("--batch_size",     type=int,   default=32)
    parser.add_argument("--target_lr",      type=float, default=1e-3)
    parser.add_argument("--weight_decay",   type=float, default=1e-4)
    parser.add_argument("--augment_factor", type=int,   default=3)
    parser.add_argument("--val_split",      type=float, default=0.2)
    parser.add_argument("--warmup_epochs",  type=int,   default=5)
    parser.add_argument("--patience",       type=int,   default=15)
    args = parser.parse_args()

    root         = _ROOT
    room_dir     = root / "datasets" / args.room
    model_dir    = root / "models"   / args.room
    progress_path = root / "progress" / "training_progress.json"

    model_dir.mkdir(parents=True, exist_ok=True)

    # ── initial status ────────────────────────────────────────────────────────
    _write_progress(progress_path, {
        "status": "starting", "epoch": 0, "total_epochs": args.epochs,
        "train_loss": 0, "val_loss": 0, "train_accuracy": 0, "val_accuracy": 0,
        "lr": args.target_lr, "history": {}, "final_metrics": None, "error": None,
    })

    try:
        # ── GPU check ─────────────────────────────────────────────────────────
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            print(f"[trainer] GPU detected: {[g.name for g in gpus]}")
            tf.config.experimental.set_memory_growth(gpus[0], True)
        else:
            print("[trainer] No GPU — training on CPU")

        # ── load & preprocess ─────────────────────────────────────────────────
        print(f"[trainer] Loading dataset from {room_dir}")
        raw, labels_raw = _load_raw_dataset(room_dir)

        pipeline  = PreprocessingPipeline()
        extractor = FeatureExtractor()

        X, y = _preprocess_and_extract(raw, labels_raw, pipeline, extractor)
        n_sub = X.shape[2]
        print(f"[trainer] Feature tensor shape: {X.shape}  (n_sub={n_sub})")

        # ── train/val split ───────────────────────────────────────────────────
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y,
            test_size=args.val_split,
            random_state=42,
            stratify=y,
        )

        # ── augmentation (training set only) ──────────────────────────────────
        if args.augment_factor > 0:
            before = len(X_tr)
            X_tr, y_tr = augment_dataset(X_tr, y_tr, factor=args.augment_factor, seed=0)
            print(f"[trainer] Augmented: {before} → {len(X_tr)} training samples")

        print(f"[trainer] Train={len(X_tr)}  Val={len(X_val)}")

        # ── build model ───────────────────────────────────────────────────────
        n_classes = len(np.unique(y))
        model = build_model(n_sub=n_sub, n_classes=n_classes)
        model.summary(print_fn=lambda s: print(f"[trainer] {s}"))

        loss = FocalLossWithLabelSmoothing(
            gamma=2.0,
            alpha=[1.0, 1.5, 2.0, 2.5][:n_classes],
            label_smoothing=0.1,
            n_classes=n_classes,
        )
        compile_model(model, loss,
                      target_lr=args.target_lr,
                      weight_decay=args.weight_decay)

        callbacks = make_callbacks(
            target_lr=args.target_lr,
            warmup_epochs=args.warmup_epochs,
            patience=args.patience,
            progress_path=str(progress_path),
            total_epochs=args.epochs,
        )

        # ── train ─────────────────────────────────────────────────────────────
        history = model.fit(
            X_tr, y_tr,
            validation_data=(X_val, y_val),
            epochs=args.epochs,
            batch_size=args.batch_size,
            callbacks=callbacks,
            verbose=0,
        )

        # ── final evaluation on validation set ────────────────────────────────
        y_pred_prob = model.predict(X_val, batch_size=64, verbose=0)
        y_pred      = np.argmax(y_pred_prob, axis=1)

        acc   = float(accuracy_score(y_val, y_pred))
        cm    = confusion_matrix(y_val, y_pred).tolist()
        report = classification_report(
            y_val, y_pred,
            target_names=CLASS_NAMES[:n_classes],
            output_dict=True,
        )

        per_class = {}
        for name in CLASS_NAMES[:n_classes]:
            if name in report:
                per_class[name] = {
                    "precision": round(report[name]["precision"], 4),
                    "recall":    round(report[name]["recall"],    4),
                    "f1":        round(report[name]["f1-score"],  4),
                    "support":   int(report[name]["support"]),
                }

        final_metrics = {
            "val_accuracy":     round(acc, 4),
            "confusion_matrix": cm,
            "per_class":        per_class,
            "n_classes":        n_classes,
            "class_names":      CLASS_NAMES[:n_classes],
        }

        # ── save model ────────────────────────────────────────────────────────
        model_path = model_dir / "model.keras"
        model.save(str(model_path))
        print(f"[trainer] Model saved → {model_path}")

        meta = {
            "room":         args.room,
            "n_sub":        n_sub,
            "n_classes":    n_classes,
            "class_names":  CLASS_NAMES[:n_classes],
            "val_accuracy": round(acc, 4),
            "trained_at":   time.strftime("%Y-%m-%d %H:%M"),
            "epochs_run":   len(history.history["loss"]),
        }
        with open(model_dir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

        # ── write final progress ──────────────────────────────────────────────
        with open(progress_path) as f:
            prog = json.load(f)
        prog["status"]        = "done"
        prog["final_metrics"] = final_metrics
        _write_progress(progress_path, prog)

        print(f"[trainer] Done. Val accuracy: {acc:.1%}")

    except Exception as exc:
        import traceback
        err = traceback.format_exc()
        print(f"[trainer] ERROR:\n{err}", file=sys.stderr)
        try:
            with open(progress_path) as f:
                prog = json.load(f)
        except Exception:
            prog = {}
        prog["status"] = "error"
        prog["error"]  = str(exc)
        _write_progress(progress_path, prog)
        sys.exit(1)


if __name__ == "__main__":
    main()
