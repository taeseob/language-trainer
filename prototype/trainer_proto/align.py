"""시간 정렬 (설계 8장).

- 특징: CMVN을 적용한 MFCC(c1–c12)와 변화량. 음높이와 음량은 넣지 않는다.
- 성도 길이 보정(VTLN): 사용자 쪽 멜 필터 축의 배율 alpha를 바꿔 가며 정렬 비용이 가장 낮은 값을 고른다.
- 제한된 DTW: 대각선 주변 띠 안에서, 기울기 1/3–3의 대칭 걸음으로 경로를 찾는다.
  시작점과 끝점은 open_end_frames만큼 자유롭다.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from .analysis import Analysis
from .config import Config
from .features import cmvn, deltas, mfcc_from_power, moving_average
from .segments import runs

_START = 9


@dataclass
class Alignment:
    path_i: np.ndarray  # 원어민 프레임 번호(전체 녹음 기준)
    path_j: np.ndarray  # 사용자 프레임 번호
    alpha: float
    cost: float  # 경로의 평균 거리
    baseline: float  # 무작위 프레임 쌍의 평균 거리
    tempo: float  # 사용자 길이 / 원어민 길이 (말소리 구간, 쉼 포함)
    user_static: np.ndarray  # 고른 alpha로 구한 사용자 MFCC(CMVN), 차이 지도용
    ref_static: np.ndarray
    # 쉼을 줄인 프레임열 위의 경로 (정렬 이상 찾기용)
    ref_idx: np.ndarray = None  # 줄인 열의 k번째 = 원어민 프레임 ref_idx[k]
    usr_idx: np.ndarray = None
    path_ri: np.ndarray = None
    path_rj: np.ndarray = None

    @property
    def cost_ratio(self) -> float:
        return self.cost / self.baseline if self.baseline > 0 else 1.0

    @property
    def reduced_tempo(self) -> float:
        """쉼을 줄인 길이의 비율 (조음 속도에 가깝다)."""
        return len(self.usr_idx) / max(len(self.ref_idx), 1)


def band_mask(n: int, m: int, cfg: Config) -> np.ndarray:
    i = np.arange(n)[:, None]
    j = np.arange(m)[None, :]
    center = i * (m - 1) / max(n - 1, 1)
    r = max(cfg.band_min_frames, cfg.band_frac * max(n, m))
    return np.abs(j - center) <= r


def dtw(C: np.ndarray, open_k: int):
    """대칭 걸음 DTW. 반환: (경로 i, 경로 j, 정규화 비용).

    걸음과 가중치(괄호 안은 지나는 칸):
      (1,1): 2C(i,j)
      (1,2): 2C(i,j-1) + C(i,j)            (2,1): 2C(i-1,j) + C(i,j)
      (1,3): 2C(i,j-2) + C(i,j-1) + C(i,j) (3,1): 2C(i-2,j) + C(i-1,j) + C(i,j)
    걸음마다 가중치 합이 가로+세로 길이와 같으므로 비용을 (i+j+2)로 나눠 정규화한다.
    """
    n, m = C.shape
    D = np.full((n, m), np.inf)
    S = np.full((n, m), -1, dtype=np.int8)
    k0 = min(open_k, m)
    D[0, :k0] = 2 * C[0, :k0]
    S[0, :k0] = _START
    k1 = min(open_k, n)
    D[:k1, 0] = 2 * C[:k1, 0]
    S[:k1, 0] = _START
    for i in range(1, n):
        ci = C[i]
        best = np.full(m, np.inf)
        arg = np.full(m, -1, dtype=np.int8)

        def offer(cand, code):
            upd = cand < best
            best[upd] = cand[upd]
            arg[upd] = code

        cand = np.full(m, np.inf)
        cand[1:] = D[i - 1, :-1] + 2 * ci[1:]
        offer(cand, 0)
        if m > 2:
            cand = np.full(m, np.inf)
            cand[2:] = D[i - 1, :-2] + 2 * ci[1:-1] + ci[2:]
            offer(cand, 1)
        if i >= 2:
            cand = np.full(m, np.inf)
            cand[1:] = D[i - 2, :-1] + 2 * C[i - 1, 1:] + ci[1:]
            offer(cand, 2)
        if m > 3:
            cand = np.full(m, np.inf)
            cand[3:] = D[i - 1, :-3] + 2 * ci[1:-2] + ci[2:-1] + ci[3:]
            offer(cand, 3)
        if i >= 3:
            cand = np.full(m, np.inf)
            cand[1:] = D[i - 3, :-1] + 2 * C[i - 2, 1:] + C[i - 1, 1:] + ci[1:]
            offer(cand, 4)
        D[i, 1:] = best[1:]
        S[i, 1:] = arg[1:]

    ends = [(n - 1, j) for j in range(max(0, m - open_k), m)]
    ends += [(i, m - 1) for i in range(max(0, n - open_k), n)]
    scores = [D[i, j] / (i + j + 2) for i, j in ends]
    ie, je = ends[int(np.argmin(scores))]
    cost = float(min(scores))
    if not np.isfinite(cost):
        return None
    path = []
    i, j = ie, je
    while True:
        path.append((i, j))
        s = S[i, j]
        if s == _START:
            break
        if s == 0:
            i, j = i - 1, j - 1
        elif s == 1:
            path.append((i, j - 1))
            i, j = i - 1, j - 2
        elif s == 2:
            path.append((i - 1, j))
            i, j = i - 2, j - 1
        elif s == 3:
            path += [(i, j - 1), (i, j - 2)]
            i, j = i - 1, j - 3
        elif s == 4:
            path += [(i - 1, j), (i - 2, j)]
            i, j = i - 3, j - 1
        else:
            raise RuntimeError("DTW 역추적 실패")
    path.reverse()
    p = np.array(path)
    return p[:, 0], p[:, 1], cost


def _align_features(a: Analysis, mfcc: np.ndarray) -> np.ndarray:
    full = np.hstack([mfcc, deltas(mfcc)])
    return cmvn(full, ~a.silence)


def _run_dtw(X: np.ndarray, Y: np.ndarray, cfg: Config, step: int = 1):
    Xs, Ys = X[::step], Y[::step]
    C = cdist(Xs, Ys)
    C[~band_mask(len(Xs), len(Ys), cfg)] = np.inf
    return dtw(C, max(2, cfg.open_end_frames // step))


PAUSE_KEEP_FRAMES = 3


def kept_frames(a: Analysis) -> np.ndarray:
    """정렬에 쓰는 프레임: 말소리 구간에서 쉼을 앞 3프레임만 남기고 줄인다.

    쉼은 9.6에서 따로 비교하므로, 정렬이 쉼 길이 차이 때문에 이웃 음절을 늘이거나 줄이지 않게 한다.
    """
    s, e = a.region
    keep = np.ones(a.n_frames, bool)
    for p0, p1 in a.pauses:
        keep[p0 + PAUSE_KEEP_FRAMES : p1] = False
    return np.flatnonzero(keep[s:e]) + s


def align(ref: Analysis, usr: Analysis, cfg: Config) -> Alignment | None:
    ref_idx = kept_frames(ref)
    usr_idx = kept_frames(usr)
    rs, re_ = ref.region
    us, ue = usr.region
    X = _align_features(ref, ref.mfcc)[ref_idx]
    cache = {}

    def usr_feats(alpha):
        if alpha not in cache:
            c = mfcc_from_power(usr.power, cfg, alpha)
            cache[alpha] = (c, _align_features(usr, c)[usr_idx])
        return cache[alpha]

    lo, hi = cfg.vtln_range
    coarse = np.round(np.arange(lo, hi + 1e-9, cfg.vtln_coarse_step), 4)
    scores = {}
    for a in coarse:
        r = _run_dtw(X, usr_feats(float(a))[1], cfg, step=2)
        scores[float(a)] = r[2] if r else np.inf
    best = min(scores, key=scores.get)
    fine = sorted({round(min(hi, max(lo, best + d)), 4) for d in (-cfg.vtln_fine_step, 0.0, cfg.vtln_fine_step)})
    results = {}
    for a in fine:
        r = _run_dtw(X, usr_feats(float(a))[1], cfg)
        if r:
            results[float(a)] = r
    if not results:
        return None
    alpha = min(results, key=lambda k: results[k][2])
    pi, pj, cost = results[alpha]
    c_usr = usr_feats(alpha)[0]
    ref_static = cmvn(ref.mfcc, ~ref.silence)
    usr_static = cmvn(c_usr, ~usr.silence)
    # 정렬 신뢰도의 기준: 정렬 특징끼리 무작위로 짝지은 프레임의 평균 거리
    Y = usr_feats(alpha)[1]
    rng = np.random.default_rng(0)
    ia = rng.integers(0, len(X), 4000)
    ja = rng.integers(0, len(Y), 4000)
    baseline = float(np.linalg.norm(X[ia] - Y[ja], axis=1).mean())
    path_cost = float(np.linalg.norm(X[pi] - Y[pj], axis=1).mean())
    tempo = (ue - us) / max(re_ - rs, 1)
    return Alignment(path_i=ref_idx[pi], path_j=usr_idx[pj], alpha=alpha, cost=path_cost,
                     baseline=baseline, tempo=tempo, user_static=usr_static, ref_static=ref_static,
                     ref_idx=ref_idx, usr_idx=usr_idx, path_ri=pi, path_rj=pj)


def ref_to_user_map(al: Alignment, n_ref: int, n_usr: int) -> np.ndarray:
    """원어민 프레임마다 대응하는 사용자 프레임(실수, 경로 칸들의 평균)."""
    return _map(al.path_i, al.path_j, n_ref, n_usr, al.tempo)


def user_to_ref_map(al: Alignment, n_ref: int, n_usr: int) -> np.ndarray:
    return _map(al.path_j, al.path_i, n_usr, n_ref, 1.0 / al.tempo)


def _map(src, dst, n_src, n_dst, slope):
    sums = np.bincount(src, weights=dst, minlength=n_src)[:n_src]
    cnt = np.bincount(src, minlength=n_src)[:n_src]
    m = np.full(n_src, np.nan)
    ok = cnt > 0
    m[ok] = sums[ok] / cnt[ok]
    s0, s1 = int(src[0]), int(src[-1])
    m[:s0] = m[s0] - (s0 - np.arange(s0)) * slope
    m[s1 + 1 :] = m[s1] + (np.arange(s1 + 1, n_src) - s1) * slope
    idx = np.arange(n_src)
    bad = np.isnan(m)
    if bad.any():
        m[bad] = np.interp(idx[bad], idx[~bad], m[~bad])
    return np.clip(m, 0, n_dst - 1)


@dataclass
class PathAnomaly:
    side: str  # "user": 사용자 쪽 시간만 흐름, "ref": 원어민 쪽 시간만 흐름
    ref_span: tuple  # 원어민 프레임 [시작, 끝)
    user_span: tuple  # 사용자 프레임 [시작, 끝)
    excess_frames: float


def path_anomalies(al: Alignment, cfg: Config) -> list[PathAnomaly]:
    """말 빠르기 비율을 뺀 뒤 한쪽 시간만 일정 길이 이상 흘러간 곳 (설계 9.3).

    쉼을 줄인 프레임열 위에서 찾으므로 쉼 길이 차이는 여기에 잡히지 않는다(9.6에서 다룬다).
    """
    pi, pj = al.path_ri, al.path_rj
    tempo = al.reduced_tempo
    out = []
    for side, src, dst, rate in (("user", pi, pj, tempo), ("ref", pj, pi, 1.0 / tempo)):
        s0 = int(src[0])
        cnt = np.bincount(src - s0).astype(float)
        smooth = moving_average(cnt, 5)
        mask = smooth > max(1.5 * rate, rate + 0.5)
        for a, b in runs(mask):
            excess = float((cnt[a:b] - rate).sum())
            if excess < cfg.anomaly_min_frames:
                continue
            sel = (src >= a + s0) & (src < b + s0)
            d0, d1 = int(dst[sel].min()), int(dst[sel].max())
            s_a, s_b = a + s0, b + s0 - 1
            if side == "user":
                ref_span = (int(al.ref_idx[s_a]), int(al.ref_idx[s_b]) + 1)
                usr_span = (int(al.usr_idx[d0]), int(al.usr_idx[d1]) + 1)
            else:
                ref_span = (int(al.ref_idx[d0]), int(al.ref_idx[d1]) + 1)
                usr_span = (int(al.usr_idx[s_a]), int(al.usr_idx[s_b]) + 1)
            out.append(PathAnomaly(side, ref_span, usr_span, excess))
    return out
