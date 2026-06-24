"""
CNN-LSTM model for WiFi CSI occupancy counting.

Input tensor shape: (batch, n_sub_wins, n_sub, n_features)
    n_sub_wins  = 10    time steps (each = one 200 ms sub-window)
    n_sub       = 64    subcarriers (data-dependent, set at build time)
    n_features  = 5     feature channels per subcarrier

Architecture rationale
──────────────────────
Stage 1 — TimeDistributed Conv1D  (spatial)
    At each of the 10 time steps, a 1D convolution slides across the n_sub
    axis treating each subcarrier as a position and the 5 features as
    channels.  Multiple filters learn different spatial patterns — e.g.,
    "peak at subcarrier 15 with correlated adjacent subcarriers" corresponds
    to one person's reflection profile.  Two Conv1D layers allow detection
    of both fine-grained single-subcarrier patterns and coarser multi-
    subcarrier profiles before MaxPooling reduces the spatial dimension.

Stage 2 — LSTM  (temporal)
    After spatial compression, the LSTM receives a sequence of 10
    feature vectors and learns how the spatial pattern evolves over 2 s.
    Two persons produce two overlapping breathing/motion rhythms; the LSTM
    learns their characteristic superposition rather than a single event.
    return_sequences=True in the first LSTM preserves the full sequence for
    the second LSTM to re-encode — improves temporal modelling depth without
    excessive parameter count.

Stage 3 — Dense head
    A single hidden Dense(64) consolidates temporal and spatial context
    before the softmax output.

Dropout placement:
    0.2 after Conv1D spatial block    — regularise spatial filters
    0.2 inside LSTM (input dropout)   — regularise input-gate connections
    0.1 inside LSTM (recurrent)       — regularise cell-state transitions
    0.3 before final Dense            — strongest regularisation at the head
    (small dataset → every layer needs regularisation)
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


CLASS_NAMES = ["Vacant", "1 Person", "2 Persons", "3 Persons"]


def build_model(
    n_sub:      int = 64,
    n_classes:  int = 4,
    n_sub_wins: int = 10,
    n_features: int = 5,
) -> keras.Model:
    """
    Build and return the CNN-LSTM model (uncompiled).

    Parameters
    ----------
    n_sub      : number of CSI subcarriers (from FeatureExtractor)
    n_classes  : number of occupancy classes (default 4)
    n_sub_wins : number of temporal sub-windows per sequence (default 10)
    n_features : feature channels per subcarrier (default 5)

    Returns
    -------
    keras.Model  — call model.compile() with the chosen loss and optimiser.
    """
    inp = keras.Input(shape=(n_sub_wins, n_sub, n_features), name="csi_features")

    # ── Stage 1: spatial feature extraction at each time step ─────────────────
    x = layers.TimeDistributed(
        layers.Conv1D(64, kernel_size=3, padding="same", activation="relu"),
        name="conv1d_a",
    )(inp)
    x = layers.TimeDistributed(layers.BatchNormalization(), name="bn_a")(x)

    x = layers.TimeDistributed(
        layers.Conv1D(128, kernel_size=3, padding="same", activation="relu"),
        name="conv1d_b",
    )(x)
    x = layers.TimeDistributed(layers.BatchNormalization(), name="bn_b")(x)

    x = layers.TimeDistributed(layers.MaxPooling1D(pool_size=2), name="pool")(x)
    x = layers.TimeDistributed(layers.Dropout(0.2), name="drop_conv")(x)

    # flatten spatial dim → each timestep is now a 1-D vector
    x = layers.TimeDistributed(layers.Flatten(), name="flatten")(x)
    # shape: (batch, 10, n_sub//2 * 128)

    # ── Stage 2: temporal modelling ────────────────────────────────────────────
    x = layers.LSTM(
        128,
        return_sequences=True,
        dropout=0.2,
        recurrent_dropout=0.1,
        name="lstm_a",
    )(x)

    x = layers.LSTM(
        64,
        return_sequences=False,
        name="lstm_b",
    )(x)
    # shape: (batch, 64)

    # ── Stage 3: classifier head ───────────────────────────────────────────────
    x = layers.Dense(64, activation="relu", name="dense_hidden")(x)
    x = layers.Dropout(0.3, name="drop_head")(x)
    out = layers.Dense(n_classes, activation="softmax", name="predictions")(x)

    return keras.Model(inputs=inp, outputs=out, name="cnn_lstm_csi")


def compile_model(
    model:        keras.Model,
    loss:         tf.keras.losses.Loss,
    target_lr:    float = 1e-3,
    weight_decay: float = 1e-4,
) -> keras.Model:
    """
    Compile model with AdamW starting at a low LR (warmup handled by callback).

    Parameters
    ----------
    model        : uncompiled keras.Model from build_model()
    loss         : FocalLossWithLabelSmoothing instance
    target_lr    : peak learning rate reached after warmup (default 1e-3)
    weight_decay : AdamW decoupled weight decay (default 1e-4)
    """
    # Start at 1e-6; WarmupCallback ramps this to target_lr over 5 epochs.
    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=1e-6,
        weight_decay=weight_decay,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-8,
    )

    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=["accuracy"],
    )
    return model


# ── Training callbacks ────────────────────────────────────────────────────────

class WarmupCallback(tf.keras.callbacks.Callback):
    """
    Linear LR warm-up over the first `warmup_epochs` epochs.

    Starts at 1e-6 (set in compile_model) and ramps linearly to
    `target_lr` by the end of epoch `warmup_epochs`.  After warmup the
    ReduceLROnPlateau callback takes over.
    """

    def __init__(self, warmup_epochs: int = 5, target_lr: float = 1e-3) -> None:
        super().__init__()
        self.warmup_epochs = warmup_epochs
        self.target_lr     = target_lr

    def on_epoch_begin(self, epoch: int, logs=None) -> None:
        if epoch < self.warmup_epochs:
            lr = self.target_lr * (epoch + 1) / self.warmup_epochs
            self.model.optimizer.learning_rate.assign(lr)


def make_callbacks(
    target_lr:     float = 1e-3,
    warmup_epochs: int   = 5,
    patience:      int   = 15,
    progress_path: str   = "",
    total_epochs:  int   = 150,
) -> list:
    """
    Return the standard callback list used by trainer.py.

    progress_path : absolute path to training_progress.json (written each epoch)
    """
    cbs = [
        WarmupCallback(warmup_epochs=warmup_epochs, target_lr=target_lr),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=patience,
            min_lr=1e-6,
            verbose=0,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience * 2,  # give more room than reduce-LR
            restore_best_weights=True,
            verbose=0,
        ),
    ]

    if progress_path:
        cbs.append(_ProgressCallback(progress_path, total_epochs))

    return cbs


class _ProgressCallback(tf.keras.callbacks.Callback):
    """Writes epoch metrics to a JSON file for the Windows GUI to poll."""

    def __init__(self, path: str, total_epochs: int) -> None:
        super().__init__()
        self._path         = path
        self._total        = total_epochs
        self._history: dict = {k: [] for k in
                               ("train_loss", "val_loss", "train_accuracy", "val_accuracy")}

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        import json, os
        logs = logs or {}

        self._history["train_loss"].append(float(logs.get("loss", 0)))
        self._history["val_loss"].append(float(logs.get("val_loss", 0)))
        self._history["train_accuracy"].append(float(logs.get("accuracy", 0)))
        self._history["val_accuracy"].append(float(logs.get("val_accuracy", 0)))

        payload = {
            "status":         "running",
            "epoch":          epoch + 1,
            "total_epochs":   self._total,
            "train_loss":     float(logs.get("loss", 0)),
            "val_loss":       float(logs.get("val_loss", 0)),
            "train_accuracy": float(logs.get("accuracy", 0)),
            "val_accuracy":   float(logs.get("val_accuracy", 0)),
            "lr":             float(self.model.optimizer.learning_rate),
            "history":        self._history,
            "final_metrics":  None,
            "error":          None,
        }

        os.makedirs(os.path.dirname(self._path), exist_ok=True)
        with open(self._path, "w") as f:
            json.dump(payload, f)
