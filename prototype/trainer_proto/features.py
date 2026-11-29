"""프레임 나누기, 음량, MFCC와 성도 길이 보정(VTLN) (설계 7.2, 7.3, 8장).

모든 특징은 같은 프레임 위에서 계산한다. 프레임 k의 중심은 표본 k*hop이고,
신호 밖은 0으로 채운다.
"""

import numpy as np
from scipy.fft import dct

from .config import Config


def frame_count(n_samples: int, hop: int) -> int:
    return 1 + n_samples // hop


def frame_signal(x: np.ndarray, win: int, hop: int, n_frames: int) -> np.ndarray:
    pad = win // 2
    xp = np.pad(x.astype(np.float64), (pad, pad + win))
    idx = np.arange(win)[None, :] + (np.arange(n_frames) * hop)[:, None]
    return xp[idx]


def intensity_db(x: np.ndarray, win: int, hop: int, n_frames: int) -> np.ndarray:
    """한 창(Hann) 안의 평균 제곱을 dB로 나타낸다 (기준: 1.0 = 0 dBFS)."""
    frames = frame_signal(x, win, hop, n_frames)
    w = np.hanning(win)
    energy = (frames**2 * w).sum(axis=1) / w.sum()
    return 10 * np.log10(energy + 1e-10)


def power_spectrogram(x: np.ndarray, cfg: Config, n_frames: int) -> np.ndarray:
    emph = np.append(x[:1], x[1:] - cfg.preemph * x[:-1])
    frames = frame_signal(emph, cfg.mfcc_win, cfg.hop, n_frames) * np.hamming(cfg.mfcc_win)
    return np.abs(np.fft.rfft(frames, cfg.n_fft)) ** 2


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def vtln_warp(freqs: np.ndarray, alpha: float, cfg: Config) -> np.ndarray:
    """구간별 선형 주파수 변환. 가운데 구간에서 f -> f / alpha.

    사용자 성도가 짧아 포먼트가 원어민보다 k배 높으면 alpha = k일 때 맞춰진다.
    양 끝(mel_fmin, mel_fmax)은 움직이지 않는다.
    """
    lo, hi = cfg.mel_fmin, cfg.mel_fmax
    low_cut = cfg.vtln_low_cut * max(1.0, alpha)
    high_cut = cfg.vtln_high_cut * min(1.0, alpha)
    scale = 1.0 / alpha
    f_low, f_high = scale * low_cut, scale * high_cut
    f = np.asarray(freqs, dtype=np.float64)
    out = f.copy()
    inside = (f >= lo) & (f <= hi)
    a = inside & (f < low_cut)
    b = inside & (f >= low_cut) & (f < high_cut)
    c = inside & (f >= high_cut)
    out[a] = lo + (f_low - lo) / (low_cut - lo) * (f[a] - lo)
    out[b] = scale * f[b]
    out[c] = hi + (hi - f_high) / (hi - high_cut) * (f[c] - hi)
    return out


def mel_filterbank(cfg: Config, alpha: float = 1.0) -> np.ndarray:
    freqs = np.arange(cfg.n_fft // 2 + 1) * cfg.sr / cfg.n_fft
    warped = vtln_warp(freqs, alpha, cfg) if alpha != 1.0 else freqs
    m = hz_to_mel(warped)
    pts = np.linspace(hz_to_mel(cfg.mel_fmin), hz_to_mel(cfg.mel_fmax), cfg.n_mels + 2)
    lo, ce, hi = pts[:-2, None], pts[1:-1, None], pts[2:, None]
    up = (m[None, :] - lo) / (ce - lo)
    down = (hi - m[None, :]) / (hi - ce)
    return np.maximum(0.0, np.minimum(up, down))


def mfcc_from_power(power: np.ndarray, cfg: Config, alpha: float = 1.0) -> np.ndarray:
    """c1–c12. c0(음량)는 뺀다."""
    mel = np.log(np.maximum(power @ mel_filterbank(cfg, alpha).T, 1e-10))
    return dct(mel, type=2, norm="ortho", axis=1)[:, 1 : cfg.n_ceps + 1]


def deltas(c: np.ndarray, n: int = 2) -> np.ndarray:
    padded = np.pad(c, ((n, n), (0, 0)), mode="edge")
    denom = 2 * sum(k * k for k in range(1, n + 1))
    out = np.zeros_like(c)
    for k in range(1, n + 1):
        out += k * (padded[n + k : n + k + len(c)] - padded[n - k : n - k + len(c)])
    return out / denom


def cmvn(c: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """mask(말소리 프레임)의 평균과 분산으로 정규화한다."""
    ref = c[mask] if mask.sum() >= 10 else c
    mu = ref.mean(axis=0)
    sd = ref.std(axis=0) + 1e-6
    return (c - mu) / sd


def moving_average(v: np.ndarray, width: int) -> np.ndarray:
    """NaN을 건너뛰는 이동 평균."""
    if width <= 1:
        return v.copy()
    valid = ~np.isnan(v)
    filled = np.where(valid, v, 0.0)
    k = np.ones(width)
    num = np.convolve(filled, k, mode="same")
    den = np.convolve(valid.astype(float), k, mode="same")
    out = np.full_like(v, np.nan, dtype=float)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    out[~valid] = np.nan
    return out
