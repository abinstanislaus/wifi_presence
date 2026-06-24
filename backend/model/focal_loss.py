"""
Focal Loss combined with Label Smoothing for multi-class CSI occupancy counting.

Why this combination
────────────────────
Focal Loss addresses the hard-example problem:
    During training, the boundary between "2 persons" and "3 persons" is
    genuinely ambiguous — both classes produce overlapping CSI variance
    patterns.  Standard cross-entropy gives equal weight to easy examples
    (vacant vs occupied, trivially separated) and hard ones.  Focal Loss
    down-weights easy examples via (1-p_t)^γ, forcing the model to spend
    most of its gradient budget on the hard class boundaries.

Label Smoothing addresses noisy ground truth:
    When a person records "1 person at t=40s", the CSI may briefly look
    like "2 persons" due to a multipath glitch.  Hard one-hot targets
    [0,0,1,0] force overconfident softmax outputs.  Smoothing to
    [ε/4, ε/4, 1-3ε/4, ε/4] acknowledges label uncertainty and acts as
    a regulariser — preventing extreme logit values and improving
    generalisation across rooms.

Math
────
    y_smooth  = y_onehot × (1 - ε) + ε / K        label-smoothed target
    CE        = -Σ y_smooth × log(p_k)             cross-entropy on smoothed targets
    p_t       = Σ y_onehot × p_k                   prob of the true class (not smoothed)
    focal_w   = (1 - p_t)^γ                        easy examples → small weight
    α_t       = Σ y_onehot × α_k                   per-class imbalance weight
    loss      = mean( α_t × focal_w × CE )

Class weight defaults  [vacant=1.0, 1p=1.5, 2p=2.0, 3p=2.5]:
    Vacant data is typically the easiest and most abundant — it gets the
    lowest weight.  3-person examples are rare and hard — highest weight.
"""

from __future__ import annotations

import tensorflow as tf


class FocalLossWithLabelSmoothing(tf.keras.losses.Loss):
    """
    Parameters
    ----------
    gamma           : float  — focusing exponent (default 2.0)
    alpha           : list   — per-class weights, length = n_classes
    label_smoothing : float  — ε for label smoothing (default 0.1)
    n_classes       : int    — number of output classes (default 4)
    """

    def __init__(
        self,
        gamma:           float       = 2.0,
        alpha:           list | None = None,
        label_smoothing: float       = 0.1,
        n_classes:       int         = 4,
        name:            str         = "focal_loss_ls",
        **kwargs,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.gamma           = float(gamma)
        self.label_smoothing = float(label_smoothing)
        self.n_classes       = n_classes

        if alpha is None:
            alpha = [1.0, 1.5, 2.0, 2.5]   # vacant → 3 persons
        self._alpha = tf.constant(alpha, dtype=tf.float32)   # [n_classes]

    # ── forward ───────────────────────────────────────────────────────────────

    def call(self, y_true, y_pred: tf.Tensor) -> tf.Tensor:
        """
        Parameters
        ----------
        y_true : integer class labels [batch] or [batch,1]   (sparse)
                 OR one-hot [batch, n_classes]
        y_pred : softmax probabilities [batch, n_classes]
        """
        y_pred = tf.cast(y_pred, tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        # ── convert y_true to one-hot ─────────────────────────────────────────
        y_true = tf.cast(y_true, tf.float32)
        if y_true.shape.rank < 2 or y_true.shape[-1] == 1:
            y_int   = tf.cast(tf.squeeze(y_true, axis=-1) if y_true.shape.rank == 2
                               else y_true, tf.int32)
            y_onehot = tf.one_hot(y_int, self.n_classes, dtype=tf.float32)
        else:
            y_onehot = y_true                                       # already one-hot

        # ── label smoothing ───────────────────────────────────────────────────
        k        = tf.cast(self.n_classes, tf.float32)
        eps      = self.label_smoothing
        y_smooth = y_onehot * (1.0 - eps) + eps / k                # [batch, K]

        # ── cross-entropy on smoothed targets ─────────────────────────────────
        ce = -tf.reduce_sum(y_smooth * tf.math.log(y_pred), axis=-1)  # [batch]

        # ── focal weight (use true, un-smoothed prob) ─────────────────────────
        p_t          = tf.reduce_sum(y_onehot * y_pred, axis=-1)       # [batch]
        focal_weight = tf.pow(1.0 - p_t, self.gamma)

        # ── per-sample class weight ────────────────────────────────────────────
        alpha_t = tf.reduce_sum(y_onehot * self._alpha, axis=-1)        # [batch]

        return tf.reduce_mean(alpha_t * focal_weight * ce)

    # ── serialisation ─────────────────────────────────────────────────────────

    def get_config(self) -> dict:
        cfg = super().get_config()
        cfg.update(
            gamma=self.gamma,
            alpha=self._alpha.numpy().tolist(),
            label_smoothing=self.label_smoothing,
            n_classes=self.n_classes,
        )
        return cfg
