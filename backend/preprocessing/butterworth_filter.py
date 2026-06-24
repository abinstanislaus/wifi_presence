"""
Zero-phase Butterworth low-pass filter applied column-wise.

Why Butterworth?
    "Maximally flat magnitude" in the passband — no ripple.  Human motion
    lives in 0.1–3 Hz (walking), breathing at ~0.3 Hz.  The Butterworth
    filter passes this band cleanly and attenuates hardware noise and
    multipath interference above the cutoff without distorting the low
    frequencies we care about.

Why filtfilt (zero-phase)?
    A causal filter (lfilter) introduces a frequency-dependent phase shift,
    which would misalign the phase signal relative to the amplitude signal.
    filtfilt applies the filter twice (forward then backward), giving exactly
    zero phase shift.  This matters because we use both amplitude AND phase
    CSI as separate features.

Cutoff choice:
    Amplitude: 20 Hz cutoff — generous margin above the 3 Hz motion ceiling,
               removes high-frequency noise and hardware transients.
    Phase:     10 Hz cutoff — phase noise has a wider spectrum, tighter
               cutoff improves signal quality without losing motion content.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt


class ButterworthFilter:
    """
    Zero-phase Butterworth low-pass filter.

    Parameters
    ----------
    cutoff : float
        Cutoff frequency in Hz.
    fs : float
        Sampling frequency in Hz (ESP32 CSI rate, typically 100 Hz).
    order : int
        Filter order.  Higher order = sharper rolloff, more ringing.
        Order 4 is a good practical choice.
    """

    # filtfilt needs at least (3 * padlen + 1) samples where
    # padlen = max(len(a), len(b)) - 1.  For order-4 Butterworth, padlen ≈ 12.
    MIN_SAMPLES = 27

    def __init__(self, cutoff: float, fs: float = 100.0, order: int = 4) -> None:
        self.cutoff = cutoff
        self.fs     = fs
        self.order  = order
        # Pre-compute coefficients at construction time (cheap, done once).
        nyq       = fs / 2.0
        norm_freq = cutoff / nyq          # normalised to [0, 1]
        self._b, self._a = butter(order, norm_freq, btype="low", analog=False)

    def apply(self, x: np.ndarray) -> np.ndarray:
        """
        Apply zero-phase Butterworth filter column-wise.

        Parameters
        ----------
        x : np.ndarray, shape [N, n_subcarriers]  or  [N]
            Input signal.

        Returns
        -------
        np.ndarray, same shape, dtype float32.
            Filtered signal.  If N < MIN_SAMPLES the input is returned
            unchanged (too short for filtfilt padding).
        """
        x = x.astype(np.float32, copy=True)

        if x.shape[0] < self.MIN_SAMPLES:
            return x

        if x.ndim == 1:
            return filtfilt(self._b, self._a, x).astype(np.float32)

        out = np.empty_like(x)
        for col in range(x.shape[1]):
            out[:, col] = filtfilt(self._b, self._a, x[:, col])
        return out


class PreprocessingPipeline:
    """
    Convenience wrapper: Hampel → Butterworth for both amplitude and phase.

    This is what the feature extractor and the GUI recording path should call.

    Parameters
    ----------
    fs          : CSI sampling rate (Hz)
    hampel_k    : Hampel half-window size
    hampel_t    : Hampel threshold (sigma multiplier)
    amp_cutoff  : Butterworth cutoff for amplitude (Hz)
    phase_cutoff: Butterworth cutoff for phase (Hz)
    order       : Butterworth filter order
    """

    def __init__(
        self,
        fs: float           = 100.0,
        hampel_k: int       = 10,
        hampel_t: float     = 3.0,
        amp_cutoff: float   = 20.0,
        phase_cutoff: float = 10.0,
        order: int          = 4,
    ) -> None:
        # import here to avoid circular dependency at module level
        from .hampel_filter import HampelFilter

        self._hampel     = HampelFilter(k=hampel_k, threshold=hampel_t)
        self._amp_lpf    = ButterworthFilter(amp_cutoff,   fs=fs, order=order)
        self._phase_lpf  = ButterworthFilter(phase_cutoff, fs=fs, order=order)

    def process(self, raw: np.ndarray):
        """
        Parameters
        ----------
        raw : np.ndarray, shape [N, 2 * n_sub]
            First n_sub columns = amplitude, last n_sub columns = phase,
            as produced by SerialReader (amp | phase concatenated).

        Returns
        -------
        amp   : np.ndarray [N, n_sub]  float32, filtered amplitude
        phase : np.ndarray [N, n_sub]  float32, filtered phase
        """
        n_sub  = raw.shape[1] // 2
        amp    = raw[:, :n_sub].astype(np.float32)
        phase  = raw[:, n_sub:].astype(np.float32)

        amp   = self._hampel.apply(amp)
        phase = self._hampel.apply(phase)

        amp   = self._amp_lpf.apply(amp)
        phase = self._phase_lpf.apply(phase)

        return amp, phase
