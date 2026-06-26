"""
Hampel filter — per-column outlier replacement using a sliding window median.

Algorithm (per column, per time step t):
    1. Collect window  W = x[t-k : t+k+1]  (size 2k+1)
    2. median = median(W)
    3. MAD    = median(|W - median|)
    4. sigma  = 1.4826 * MAD          # consistent estimator of std dev
    5. If |x[t] - median| > threshold * sigma  →  replace x[t] with median

Why 1.4826?
    For a Gaussian distribution, MAD ≈ 0.6745 * σ, so
    σ_est = MAD / 0.6745 = 1.4826 * MAD  makes sigma scale-consistent with
    the standard deviation.  This lets `threshold=3` correspond to the familiar
    "3-sigma rule".

CSI relevance:
    Raw CSI amplitude and phase contain sudden large spikes from packet
    collisions, multipath glitches, and hardware transients.  These spikes
    have durations of 1-2 samples — exactly what the Hampel filter catches
    without smearing the underlying human-motion signal.
"""

from __future__ import annotations

import numpy as np


class HampelFilter:
    """
    Vectorised Hampel filter applied column-wise to a 2-D array.

    Parameters
    ----------
    k : int
        Half-window size.  Full window = 2k+1 samples.
        k=10 → 21-sample window at 100 Hz = 210 ms context per point.
    threshold : float
        Outlier threshold in units of estimated sigma.  3.0 = 3-sigma rule.
    """

    def __init__(self, k: int = 10, threshold: float = 3.0) -> None:
        self.k         = k
        self.threshold = threshold

    def apply(self, x: np.ndarray) -> np.ndarray:
        """
        Apply the Hampel filter to every column of x independently.

        Parameters
        ----------
        x : np.ndarray, shape [N, n_subcarriers]
            Input signal.  Rows = time steps, columns = subcarriers.

        Returns
        -------
        np.ndarray, same shape as x, dtype float32.
            Copy of x with outliers replaced by the local median.
        """
        if x.ndim == 1:
            return self._apply_1d(x.astype(np.float32, copy=False))

        x = x.astype(np.float32, copy=True)
        for col in range(x.shape[1]):
            x[:, col] = self._apply_1d(x[:, col])
        return x

    # ── internal ──────────────────────────────────────────────────────────────

    def _apply_1d(self, s: np.ndarray) -> np.ndarray:
        """
        Vectorised Hampel filter on a 1-D signal using sliding_window_view.
        Edge handling: signal is padded with edge values before windowing.
        """
        from numpy.lib.stride_tricks import sliding_window_view

        k   = self.k
        win = 2 * k + 1

        # Pad edges so every sample gets a full-width window
        padded  = np.pad(s, k, mode="edge")
        windows = sliding_window_view(padded, win)   # [N, win], zero-copy view

        medians = np.median(windows, axis=1)
        mads    = np.median(np.abs(windows - medians[:, None]), axis=1)
        sigmas  = 1.4826 * mads

        out      = s.copy()
        outliers = (sigmas > 0) & (np.abs(s - medians) > self.threshold * sigmas)
        out[outliers] = medians[outliers]
        return out
