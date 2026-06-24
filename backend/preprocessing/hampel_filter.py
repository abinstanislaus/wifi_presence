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
        Apply Hampel filter to a 1-D signal s of length N.

        Edge handling: window is clamped to [0, N) so boundary samples
        use an asymmetric (but still valid) window.
        """
        N      = len(s)
        out    = s.copy()
        k      = self.k
        thresh = self.threshold

        for t in range(N):
            lo  = max(0, t - k)
            hi  = min(N, t + k + 1)
            win = s[lo:hi]

            med   = np.median(win)
            mad   = np.median(np.abs(win - med))
            sigma = 1.4826 * mad

            # Avoid division-by-zero on constant windows (sigma == 0).
            # A constant window has no outlier by definition.
            if sigma > 0 and abs(s[t] - med) > thresh * sigma:
                out[t] = med

        return out
