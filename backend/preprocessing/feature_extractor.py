"""
5-parameter feature extraction matrix.

Windowing strategy
──────────────────
                          ← 2 seconds (200 samples at 100 Hz) →
  ┌──────────────────────────────────────────────────────────────┐
  │  sub-win 0  │  sub-win 1  │ ... │  sub-win 9  │   one sequence
  │  (20 samp)  │  (20 samp)  │     │  (20 samp)  │
  └──────────────────────────────────────────────────────────────┘
                    ↕ stride = 20 samples (200 ms) between sequences
                      → 50 % of a sub-window, doubles dataset size

The outer loop slides this 200-sample window across the full recording
buffer.  For each window we compute a [10, n_sub, 5] feature tensor.

Feature index (last axis)
─────────────────────────
  0 — Amplitude variance   : var( |H_i| ) over 20 samples → captures
      how much each subcarrier fluctuates.  More people = higher
      variance on more subcarriers.

  1 — Phase variance       : var( ∠H_i ) over 20 samples → phase is
      sensitive to small path-length changes (millimeter scale).
      Complements amplitude in distinguishing person count.

  2 — Mean amplitude       : mean( |H_i| ) → encodes the baseline
      attenuation profile of the room / person positions.

  3 — Adjacent-subcarrier correlation
        ρ_i = Pearson corr( |H_i|, |H_{i+1}| ) over 20 samples
      Multiple people create independent scattering centres that
      decorrelate specific subcarrier pairs.

  4 — Motion-band energy (from full-window FFT)
        E_i = max( |FFT( |H_i| )[1 Hz – 3 Hz bins]| )
      Human motion (walking 1-2 Hz, breathing 0.2-0.5 Hz) creates
      periodic amplitude variation.  Computed over the full 200-sample
      window for proper 0.5 Hz resolution, then tiled to all sub-windows.

Model input shape: [batch, 10, n_sub, 5]
    → TimeDistributed Conv1D processes the n_sub axis at each time step
    → LSTM processes the 10 time-step sequence
"""

from __future__ import annotations

import numpy as np


class FeatureExtractor:
    """
    Convert filtered CSI (amplitude + phase) into CNN-LSTM-ready feature tensors.

    Parameters
    ----------
    fs           : float   — CSI sampling rate in Hz (default 100)
    sub_win_ms   : int     — sub-window duration in ms (default 200)
    n_sub_wins   : int     — number of sub-windows per sequence (default 10)
    stride_ms    : int     — stride between outer windows in ms (default 200)
    motion_lo_hz : float   — lower bound of motion frequency band (default 0.5)
    motion_hi_hz : float   — upper bound of motion frequency band (default 3.0)
    """

    def __init__(
        self,
        fs:           float = 100.0,
        sub_win_ms:   int   = 200,
        n_sub_wins:   int   = 10,
        stride_ms:    int   = 200,
        motion_lo_hz: float = 0.5,
        motion_hi_hz: float = 3.0,
    ) -> None:
        self.fs          = fs
        self.n_sub_wins  = n_sub_wins

        self._sub_win    = int(sub_win_ms * fs / 1000)          # 20 samples
        self._win_size   = self._sub_win * n_sub_wins            # 200 samples
        self._stride     = int(stride_ms * fs / 1000)           # 20 samples

        # Pre-compute motion-band frequency indices for the full-window FFT.
        # FFT over 200 samples at 100 Hz → bin width = 0.5 Hz
        n_fft         = self._win_size
        freqs         = np.fft.rfftfreq(n_fft, d=1.0 / fs)     # [101]
        self._motion_mask = (freqs >= motion_lo_hz) & (freqs <= motion_hi_hz)

    # ── public API ────────────────────────────────────────────────────────────

    @property
    def win_size(self) -> int:
        """Minimum number of filtered samples needed for one sequence."""
        return self._win_size

    @property
    def output_shape(self) -> tuple[int, int, int]:
        """Shape of one feature tensor (without batch dim): (10, n_sub, 5)."""
        return (self.n_sub_wins, -1, 5)  # n_sub is data-dependent

    def extract_sequence(
        self, amp: np.ndarray, phase: np.ndarray
    ) -> np.ndarray:
        """
        Build one feature tensor from exactly win_size samples.

        Parameters
        ----------
        amp   : [win_size, n_sub]  filtered amplitude
        phase : [win_size, n_sub]  filtered phase

        Returns
        -------
        np.ndarray, shape [n_sub_wins, n_sub, 5], dtype float32
        """
        assert amp.shape[0] == self._win_size, (
            f"amp must have exactly {self._win_size} rows, got {amp.shape[0]}"
        )
        n_sub    = amp.shape[1]
        features = np.zeros((self.n_sub_wins, n_sub, 5), dtype=np.float32)

        # ── Feature 4: motion-band energy (full-window FFT, tiled later) ─────
        # Shape: [n_fft_bins, n_sub] — compute once for the whole 200-sample window
        fft_mag       = np.abs(np.fft.rfft(amp, axis=0))              # [101, n_sub]
        motion_energy = np.max(fft_mag[self._motion_mask, :], axis=0) # [n_sub]

        # ── Sub-window loop (features 0-3) ────────────────────────────────────
        for t in range(self.n_sub_wins):
            s = t * self._sub_win
            e = s + self._sub_win

            a_chunk = amp[s:e]      # [20, n_sub]
            p_chunk = phase[s:e]    # [20, n_sub]

            # 0 — amplitude variance
            features[t, :, 0] = np.var(a_chunk, axis=0)

            # 1 — phase variance
            features[t, :, 1] = np.var(p_chunk, axis=0)

            # 2 — mean amplitude
            features[t, :, 2] = np.mean(a_chunk, axis=0)

            # 3 — adjacent-subcarrier Pearson correlation (vectorised)
            features[t, :, 3] = self._adjacent_corr(a_chunk)

            # 4 — motion-band energy (same for all sub-windows in this sequence)
            features[t, :, 4] = motion_energy

        return features

    def extract_dataset(
        self,
        amp:   np.ndarray,
        phase: np.ndarray,
    ) -> np.ndarray:
        """
        Slide the extraction window across a full recording and return all sequences.

        Parameters
        ----------
        amp   : [N_total, n_sub]  filtered amplitude (entire recording)
        phase : [N_total, n_sub]  filtered phase

        Returns
        -------
        np.ndarray, shape [N_sequences, n_sub_wins, n_sub, 5], dtype float32
        """
        N        = amp.shape[0]
        n_sub    = amp.shape[1]
        stride   = self._stride
        win_size = self._win_size

        # pre-allocate output (avoids repeated list appending)
        n_seqs = max(0, (N - win_size) // stride + 1)
        out    = np.empty((n_seqs, self.n_sub_wins, n_sub, 5), dtype=np.float32)

        for idx in range(n_seqs):
            start = idx * stride
            end   = start + win_size
            out[idx] = self.extract_sequence(amp[start:end], phase[start:end])

        return out

    def realtime_window(
        self,
        amp_buf:   np.ndarray,
        phase_buf: np.ndarray,
    ) -> np.ndarray | None:
        """
        Extract a single sequence from the tail of a ring buffer.

        Call this on every new sample for live inference.  Returns None
        if the buffer holds fewer than win_size samples yet.

        Parameters
        ----------
        amp_buf   : [M, n_sub]  recent filtered amplitude samples (M ≥ win_size)
        phase_buf : [M, n_sub]  recent filtered phase samples

        Returns
        -------
        np.ndarray [1, n_sub_wins, n_sub, 5] ready for model.predict()  or  None
        """
        if amp_buf.shape[0] < self._win_size:
            return None
        a = amp_buf[-self._win_size:]
        p = phase_buf[-self._win_size:]
        return self.extract_sequence(a, p)[np.newaxis]   # add batch dim

    # ── internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _adjacent_corr(a: np.ndarray) -> np.ndarray:
        """
        Vectorised Pearson correlation between each adjacent subcarrier pair.

        Parameters
        ----------
        a : [T, n_sub]

        Returns
        -------
        corr : [n_sub]  float32
            corr[i] = Pearson( a[:, i], a[:, i+1] ).
            corr[-1] is padded with corr[-2].
        """
        left  = a[:, :-1]                                          # [T, n_sub-1]
        right = a[:, 1:]                                           # [T, n_sub-1]

        mu_l  = left.mean(axis=0)
        mu_r  = right.mean(axis=0)

        num   = ((left - mu_l) * (right - mu_r)).mean(axis=0)
        std_l = left.std(axis=0)
        std_r = right.std(axis=0)
        denom = std_l * std_r

        # avoid NaN on constant windows
        safe_denom = np.where(denom < 1e-8, 1e-8, denom)
        corr_vals  = (num / safe_denom).astype(np.float32)        # [n_sub-1]

        # pad last entry so shape = [n_sub]
        return np.append(corr_vals, corr_vals[-1])
