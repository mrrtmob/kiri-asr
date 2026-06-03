"""80-dim log-mel filterbank features, numpy only.

The same recipe as Kaldi's "fbank" with the settings the model was trained on:
16 kHz, 25 ms Povey window every 10 ms, DC removal, pre-emphasis 0.97, 512-point FFT,
power spectrum, 80 triangular mel filters from 20 Hz to 7600 Hz, natural log.
Frames are centred (Kaldi's snip_edges=false): the signal is mirrored at both ends.
"""
import numpy as np

SAMPLE_RATE = 16000
WIN, SHIFT, NFFT, NUM_MEL = 400, 160, 512, 80
_EPS = float(np.finfo(np.float32).eps)


def _mel(f):
    return 1127.0 * np.log(1.0 + np.asarray(f, np.float64) / 700.0)


def _mel_banks():
    low, high = _mel(20.0), _mel(SAMPLE_RATE / 2 - 400.0)
    delta = (high - low) / (NUM_MEL + 1)
    mel = _mel(np.arange(NFFT // 2) * (SAMPLE_RATE / NFFT))[None, :]
    left = (low + np.arange(NUM_MEL) * delta)[:, None]
    centre, right = left + delta, left + 2 * delta
    up, down = (mel - left) / (centre - left), (right - mel) / (right - centre)
    w = np.where(mel <= centre, up, down)
    w[(mel <= left) | (mel >= right)] = 0.0
    return w.astype(np.float32)                     # [80, 256]


_BANKS = _mel_banks()
_WINDOW = ((0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / (WIN - 1))) ** 0.85).astype(np.float32)


def _frames_to_features(frames: np.ndarray) -> np.ndarray:
    """frames: [n, 400] raw samples -> [n, 80] log-mel."""
    x = frames.astype(np.float32)
    x = x - x.mean(axis=1, keepdims=True)
    x = np.concatenate([x[:, :1] * (1 - 0.97), x[:, 1:] - 0.97 * x[:, :-1]], axis=1)
    spec = np.fft.rfft(x * _WINDOW, n=NFFT, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2)[:, : NFFT // 2].astype(np.float32)
    return np.log(np.maximum(power @ _BANKS.T, _EPS)).astype(np.float32)


def _reflect(idx: np.ndarray, n: int) -> np.ndarray:
    """Mirror indices that fall before 0 or after n-1 back into the signal."""
    idx = np.where(idx < 0, -idx - 1, idx)
    idx = np.where(idx >= n, 2 * n - 1 - idx, idx)
    return np.clip(idx, 0, n - 1)


def fbank(samples: np.ndarray) -> np.ndarray:
    """Features of a whole 16 kHz signal at once."""
    x = np.asarray(samples, np.float32)
    n = (len(x) + SHIFT // 2) // SHIFT
    starts = np.arange(n) * SHIFT + SHIFT // 2 - WIN // 2
    idx = _reflect(starts[:, None] + np.arange(WIN)[None, :], len(x))
    return _frames_to_features(x[idx])
