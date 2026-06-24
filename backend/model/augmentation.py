"""
Data augmentation for CSI feature tensors.

Applied to the feature tensor shape [n_sub_wins, n_sub, 5] after the
preprocessing + extraction pipeline.  Each strategy simulates a physically
plausible variation in the CSI environment, making the model robust to
small changes between recording sessions.

Strategy 1 — Gaussian noise injection
    Adds zero-mean Gaussian noise to amplitude-related channels (0, 2).
    Simulates hardware noise floor variation and minor WiFi interference.
    NOT applied to phase (channels 1) or correlation/FFT features (3, 4)
    whose noise characteristics are different.

Strategy 2 — Amplitude scaling
    Multiplies all amplitude channels (0, 2) by a uniform random factor
    U(0.85, 1.15).  Simulates the person being slightly closer/farther
    from the router between sessions or a small change in transmit power.

Strategy 3 — Time shift
    Rolls the sequence along the sub-window (time) axis by ±k steps.
    Simulates recording that started slightly before or after our window
    boundaries.  Wrap-around is acceptable because within a 2-second
    stationary recording the boundary frames are nearly identical.

Strategy 4 — Subcarrier dropout
    Zeros a random 10 % of subcarrier columns across all features.
    Simulates subcarriers briefly shadowed by narrow-band interference or
    adjacent-channel activity that the Hampel filter did not fully suppress.

Usage
─────
    augment_dataset(X, y, factor=3)
        Creates `factor` augmented copies of every sample, each with a
        random combination of the four strategies, and concatenates them
        with the originals.  factor=3 → 4× dataset size.
"""

from __future__ import annotations

import numpy as np


# ── single-sample augmentation ────────────────────────────────────────────────

def augment_single(
    x:   np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Apply a random combination of all four strategies to one feature tensor.

    Parameters
    ----------
    x   : np.ndarray [n_sub_wins, n_sub, 5]  — feature tensor
    rng : numpy random Generator (created if None)

    Returns
    -------
    np.ndarray [n_sub_wins, n_sub, 5]  float32, augmented copy
    """
    if rng is None:
        rng = np.random.default_rng()

    x = x.copy().astype(np.float32)

    # ── 1. Gaussian noise on amplitude channels ───────────────────────────────
    noise_std = rng.uniform(0.005, 0.02)
    x[:, :, 0] += rng.normal(0.0, noise_std, x[:, :, 0].shape).astype(np.float32)
    x[:, :, 2] += rng.normal(0.0, noise_std, x[:, :, 2].shape).astype(np.float32)

    # ── 2. Amplitude scaling ──────────────────────────────────────────────────
    scale = rng.uniform(0.85, 1.15)
    x[:, :, 0] *= scale
    x[:, :, 2] *= scale

    # ── 3. Time shift (roll along sub-window axis) ────────────────────────────
    shift = int(rng.integers(-2, 3))   # -2, -1, 0, +1, +2
    if shift != 0:
        x = np.roll(x, shift, axis=0)

    # ── 4. Subcarrier dropout ──────────────────────────────────────────────────
    n_sub    = x.shape[1]
    n_drop   = max(1, int(0.10 * n_sub))
    drop_idx = rng.choice(n_sub, size=n_drop, replace=False)
    x[:, drop_idx, :] = 0.0

    return x


# ── dataset-level augmentation ────────────────────────────────────────────────

def augment_dataset(
    X:      np.ndarray,
    y:      np.ndarray,
    factor: int = 3,
    seed:   int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create augmented copies of every sample and concatenate with the originals.

    Each copy uses a fresh random seed so the four strategies are applied
    with independently sampled parameters.

    Parameters
    ----------
    X      : [N, n_sub_wins, n_sub, 5]  original feature tensors
    y      : [N]                          integer class labels
    factor : number of augmented copies per original (default 3)
             total output = (factor + 1) × N  samples
    seed   : base random seed for reproducibility

    Returns
    -------
    X_out : [N * (factor+1), n_sub_wins, n_sub, 5]  float32
    y_out : [N * (factor+1)]                          int32
    """
    rng    = np.random.default_rng(seed)
    N      = len(X)
    copies = [X]
    labels = [y]

    for copy_idx in range(factor):
        child_seed = int(rng.integers(0, 2**31))
        child_rng  = np.random.default_rng(child_seed + copy_idx)

        X_aug = np.empty_like(X)
        for i in range(N):
            X_aug[i] = augment_single(X[i], child_rng)

        copies.append(X_aug)
        labels.append(y)

    X_out = np.concatenate(copies, axis=0).astype(np.float32)
    y_out = np.concatenate(labels, axis=0).astype(np.int32)

    # shuffle so augmented copies aren't all grouped together
    idx = rng.permutation(len(X_out))
    return X_out[idx], y_out[idx]
