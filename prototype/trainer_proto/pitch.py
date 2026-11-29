"""피치 추출 (설계 7.1).

1. YIN의 누적 평균 정규화 차이 함수(CMND)로 프레임마다 피치 후보를 구한다.
2. pYIN처럼 임계값 분포(베타 분포)로 후보마다 확률을 준다.
3. 후보와 무성 상태를 잇는 경로를 Viterbi로 골라 옥타브 튐을 줄인다.
4. 넓은 범위로 한 번 추출한 뒤, 화자의 분포로 범위를 좁혀 다시 추출한다.
"""

import numpy as np
from scipy.stats import beta as beta_dist

from .config import Config
from .features import frame_signal

_THRESHOLDS = np.arange(1, 100) / 100.0
_ABS_MIN_PRIOR = 0.01  # 임계값 아래 최소점이 없을 때 전체 최소점에 주는 가중치
_CUM_CACHE: dict = {}


def _cum_weights(ab: tuple) -> np.ndarray:
    """임계값 0.01..0.99의 베타 분포 가중치 누적합. C++에서는 표로 고정해 둔다."""
    if ab not in _CUM_CACHE:
        w = beta_dist.pdf(_THRESHOLDS, *ab)
        _CUM_CACHE[ab] = np.concatenate([[0.0], np.cumsum(w / w.sum())])
    return _CUM_CACHE[ab]


def _weight_between(cum: np.ndarray, lo: float, hi: float) -> float:
    """lo < s <= hi 인 임계값 s들의 가중치 합."""
    a = np.searchsorted(_THRESHOLDS, lo, side="right")
    b = np.searchsorted(_THRESHOLDS, hi, side="right")
    return float(cum[b] - cum[a]) if b > a else 0.0


def _next_pow2(n: int) -> int:
    return 1 << (int(n) - 1).bit_length()


def cmnd(frames: np.ndarray, integ: int, tau_max: int) -> np.ndarray:
    """프레임별 CMND d'(tau), tau = 0..tau_max."""
    n_fft = _next_pow2(integ + tau_max + 1)
    full = np.fft.rfft(frames, n_fft)
    head = np.fft.rfft(frames[:, :integ], n_fft)
    r = np.fft.irfft(np.conj(head) * full, n_fft)[:, : tau_max + 1]
    sq = np.concatenate([np.zeros((len(frames), 1)), np.cumsum(frames**2, axis=1)], axis=1)
    taus = np.arange(tau_max + 1)
    e0 = sq[:, integ] - sq[:, 0]
    etau = sq[:, taus + integ] - sq[:, taus]
    d = np.maximum(e0[:, None] + etau - 2 * r, 0.0)
    d[:, 0] = 0.0
    out = np.ones_like(d)
    cum = np.cumsum(d[:, 1:], axis=1)
    out[:, 1:] = d[:, 1:] * taus[1:] / np.maximum(cum, 1e-12)
    return out


def _candidates(row: np.ndarray, tau_min: int, tau_max: int, max_cands: int, cum: np.ndarray):
    """한 프레임의 피치 후보 (주기, 확률). 확률 합이 유성일 확률이다."""
    seg = row[tau_min - 1 : tau_max + 2]
    mid = seg[1:-1]
    is_min = (mid < seg[:-2]) & (mid <= seg[2:]) & (mid < 1.0)
    idx = np.nonzero(is_min)[0] + tau_min
    if len(idx) == 0:
        return [], 0.0
    vals = row[idx]
    probs = np.zeros(len(idx))
    prefix_min = 1.0
    for k, v in enumerate(vals):
        if v < prefix_min:
            probs[k] = _weight_between(cum, v, prefix_min)
            prefix_min = v
    g = int(np.argmin(vals))
    probs[g] += _ABS_MIN_PRIOR * float(cum[np.searchsorted(_THRESHOLDS, vals[g], side="right")])
    out = []
    for k in np.argsort(-probs)[:max_cands]:
        if probs[k] <= 0:
            continue
        t = int(idx[k])
        a, b, c = row[t - 1], row[t], row[t + 1]
        den = a - 2 * b + c
        shift = 0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0
        out.append((t + float(np.clip(shift, -0.5, 0.5)), float(probs[k])))
    return out, float(min(probs.sum(), 1.0))


def _viterbi(cand_st: np.ndarray, cand_lp: np.ndarray, unv_lp: np.ndarray, cfg: Config):
    n, K = cand_st.shape
    ls, lsw = np.log(cfg.voicing_stay_prob), np.log(1 - cfg.voicing_stay_prob)
    inv2s2 = 0.5 / cfg.pitch_jump_sigma_st**2
    delta = np.concatenate([np.log(0.5) + cand_lp[0], [np.log(0.5) + unv_lp[0]]])
    back = np.zeros((n, K + 1), dtype=np.int16)
    for t in range(1, n):
        d = cand_st[t][None, :] - cand_st[t - 1][:, None]
        trans = ls - inv2s2 * d**2
        trans = np.where(np.isnan(trans), -np.inf, trans)
        from_v = delta[:K, None] + trans
        best_prev = np.argmax(from_v, axis=0)
        best_val = from_v[best_prev, np.arange(K)]
        from_u = delta[K] + lsw
        use_u = from_u > best_val
        new_v = np.where(use_u, from_u, best_val) + cand_lp[t]
        back[t, :K] = np.where(use_u, K, best_prev)
        v2u = delta[:K] + lsw
        kb = int(np.argmax(v2u))
        u2u = delta[K] + ls
        if v2u[kb] > u2u:
            new_u, back[t, K] = v2u[kb] + unv_lp[t], kb
        else:
            new_u, back[t, K] = u2u + unv_lp[t], K
        delta = np.concatenate([new_v, [new_u]])
    states = np.zeros(n, dtype=int)
    states[-1] = int(np.argmax(delta))
    for t in range(n - 1, 0, -1):
        states[t - 1] = back[t, states[t]]
    return states


def _track(x: np.ndarray, cfg: Config, n_frames: int, fmin: float, fmax: float,
           silence: np.ndarray | None):
    tau_min = max(2, int(np.floor(cfg.sr / fmax)))
    tau_max = int(np.ceil(cfg.sr / fmin))
    integ = max(cfg.yin_integration, tau_max)
    frames = frame_signal(x, integ + tau_max + 2, cfg.hop, n_frames)
    d = cmnd(frames, integ, tau_max + 1)
    K = cfg.max_pitch_candidates
    cum = _cum_weights(tuple(cfg.yin_beta))
    cand_st = np.full((n_frames, K), np.nan)
    cand_lp = np.full((n_frames, K), -np.inf)
    cand_f = np.full((n_frames, K), np.nan)
    vprob = np.zeros(n_frames)
    for t in range(n_frames):
        if silence is not None and silence[t]:
            continue
        cands, pv = _candidates(d[t], tau_min, tau_max, K, cum)
        vprob[t] = pv
        for k, (tau, p) in enumerate(cands):
            f = cfg.sr / tau
            cand_f[t, k] = f
            cand_st[t, k] = 12 * np.log2(f / 100.0)
            cand_lp[t, k] = np.log(max(p, 1e-12))
    unv_lp = np.log(np.maximum(1.0 - vprob, 1e-3))
    states = _viterbi(cand_st, cand_lp, unv_lp, cfg)
    f0 = np.full(n_frames, np.nan)
    voiced = states < K
    f0[voiced] = cand_f[np.nonzero(voiced)[0], states[voiced]]
    return f0, vprob


def _clean(f0: np.ndarray, cfg: Config) -> np.ndarray:
    """짧은 유성 구간을 버리고, 남은 옥타브 튐을 고친다."""
    out = f0.copy()
    voiced = ~np.isnan(out)
    starts = np.flatnonzero(np.diff(np.concatenate([[0], voiced.astype(int)])) == 1)
    ends = np.flatnonzero(np.diff(np.concatenate([voiced.astype(int), [0]])) == -1) + 1
    for s, e in zip(starts, ends):
        if e - s < cfg.min_voiced_run:
            out[s:e] = np.nan
            continue
        st = 12 * np.log2(out[s:e])
        med = np.array([np.median(st[max(0, k - 3) : k + 4]) for k in range(len(st))])
        jump = st - med
        st = np.where(jump > 9, st - 12, np.where(jump < -9, st + 12, st))
        out[s:e] = 2 ** (st / 12)
    return out


def track_pitch(x: np.ndarray, cfg: Config, n_frames: int, silence: np.ndarray | None = None):
    """(f0 Hz 배열, 유성 확률). 무성 프레임은 NaN."""
    f0, vprob = _track(x, cfg, n_frames, cfg.f0_min, cfg.f0_max, silence)
    f0 = _clean(f0, cfg)
    v = f0[~np.isnan(f0)]
    if len(v) >= 20:
        q1, q3 = np.percentile(v, [25, 75])
        lo = max(cfg.f0_min, cfg.range_floor_factor * q1)
        hi = min(cfg.f0_max, cfg.range_ceil_factor * q3)
        if hi > lo * 1.5:
            f0, vprob = _track(x, cfg, n_frames, lo, hi, silence)
            f0 = _clean(f0, cfg)
    return f0, vprob


def to_semitones(f0: np.ndarray) -> tuple[np.ndarray, float]:
    """그 녹음의 피치 중앙값을 0으로 둔 반음 값."""
    v = f0[~np.isnan(f0)]
    ref = float(np.median(v)) if len(v) else 100.0
    return 12 * np.log2(f0 / ref), ref
