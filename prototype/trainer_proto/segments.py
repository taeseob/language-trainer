"""무음, 쉼, 짧은 끊김, 음절 단위, 추세선 (설계 7.2, 7.4, 7.5)."""

import numpy as np

from .config import Config


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """True가 이어지는 구간들의 [시작, 끝) 목록."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def silence_mask(intensity: np.ndarray, cfg: Config) -> np.ndarray:
    return intensity < intensity.max() - cfg.silence_db_below_max


def speech_region(silence: np.ndarray) -> tuple[int, int]:
    idx = np.flatnonzero(~silence)
    if len(idx) == 0:
        return 0, len(silence)
    return int(idx[0]), int(idx[-1]) + 1


def pauses_and_breaks(silence: np.ndarray, region: tuple[int, int], cfg: Config):
    """말소리 구간 안의 쉼(200 ms 이상)과 짧은 끊김(50–200 ms)."""
    s, e = region
    pauses, breaks = [], []
    for a, b in runs(silence[s:e]):
        a, b = a + s, b + s
        n = b - a
        if n >= cfg.pause_min_frames:
            pauses.append((int(a), int(b)))
        elif n >= cfg.break_min_frames:
            breaks.append((int(a), int(b)))
    return pauses, breaks


def find_nuclei(smooth_db: np.ndarray, voiced: np.ndarray, region: tuple[int, int],
                threshold_db: float, cfg: Config, spec: np.ndarray | None = None) -> list[int]:
    """음절 중심: 음량 봉우리 가운데 유성이고, 이웃 봉우리와의 골이 충분히 깊은 곳.

    spec(정규화한 MFCC)을 주면 한 번 더 합친다. 두 봉우리 사이가 끊김 없이 유성이고
    골의 스펙트럼이 양쪽 봉우리와 비슷하면(사이에 자음이 없으면) 한 모음 안의 음량 출렁임으로 본다.
    피치가 움직이면 배음이 포먼트를 지나가면서 한 모음 안에서도 음량이 2–3 dB 출렁이기 때문이다.
    """
    s, e = region
    seg = smooth_db[s:e]
    if len(seg) < 3:
        return []
    is_peak = (seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:])
    peaks = [int(p) + 1 + s for p in np.flatnonzero(is_peak)]
    peaks = [p for p in peaks if smooth_db[p] > threshold_db]
    r = cfg.nucleus_voicing_radius
    peaks = [p for p in peaks if voiced[max(0, p - r) : p + r + 1].any()]
    changed = True
    while changed and len(peaks) > 1:
        changed = False
        for k in range(len(peaks) - 1):
            a, b = peaks[k], peaks[k + 1]
            dip = smooth_db[a : b + 1].min()
            if min(smooth_db[a], smooth_db[b]) - dip < cfg.nucleus_dip_db:
                del peaks[k if smooth_db[a] < smooth_db[b] else k + 1]
                changed = True
                break
    changed = spec is not None
    while changed and len(peaks) > 1:
        changed = False
        for k in range(len(peaks) - 1):
            a, b = peaks[k], peaks[k + 1]
            if not voiced[a : b + 1].all():
                continue
            d = a + int(np.argmin(smooth_db[a : b + 1]))
            dist = max(np.linalg.norm(spec[d] - spec[a]), np.linalg.norm(spec[d] - spec[b]))
            if dist < cfg.nucleus_merge_spec_dist:
                del peaks[k if smooth_db[a] < smooth_db[b] else k + 1]
                changed = True
                break
    return peaks


def syllables_from_nuclei(nuclei: list[int], smooth_db: np.ndarray, region: tuple[int, int],
                          pauses: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """음절 [시작, 끝) 프레임. 이웃 중심 사이의 음량 최저점이 경계이고, 쉼은 음절에 넣지 않는다."""
    if not nuclei:
        return []
    s, e = region
    sylls = []
    start = s
    for p in pauses:
        if p[1] <= nuclei[0]:
            start = p[1]
    for k, n in enumerate(nuclei):
        if k + 1 < len(nuclei):
            nxt = nuclei[k + 1]
            between = [p for p in pauses if p[0] >= n and p[1] <= nxt]
            if between:
                end, next_start = between[0][0], between[-1][1]
            else:
                end = next_start = n + int(np.argmin(smooth_db[n:nxt]))
        else:
            end = e
            for p in pauses:
                if p[0] >= n:
                    end = min(end, p[0])
            next_start = end
        sylls.append((int(start), int(max(end, start + 1))))
        start = next_start
    return sylls


def phrases_from_syllables(sylls: list[tuple[int, int]]) -> list[list[int]]:
    """쉼으로 나뉜 구. 각 구는 음절 번호 목록이다."""
    if not sylls:
        return []
    phrases = [[0]]
    for k in range(1, len(sylls)):
        if sylls[k][0] > sylls[k - 1][1]:
            phrases.append([k])
        else:
            phrases[-1].append(k)
    return phrases


def phrase_spans(region: tuple[int, int], pauses: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """쉼 사이의 말소리 구간 [시작, 끝)."""
    s, e = region
    spans, cur = [], s
    for a, b in sorted(pauses):
        if a > cur:
            spans.append((cur, a))
        cur = max(cur, b)
    if e > cur:
        spans.append((cur, e))
    return spans


def trend_line(st: np.ndarray, spans: list[tuple[int, int]], cfg: Config) -> np.ndarray:
    """구마다 피치(반음)를 완만한 다항식으로 근사한다. 구 밖은 NaN."""
    hop_s = cfg.hop / cfg.sr
    out = np.full(len(st), np.nan)
    for a, b in spans:
        t = np.arange(a, b) * hop_s
        y = st[a:b]
        ok = ~np.isnan(y)
        if ok.sum() < 5:
            if ok.any():
                out[a:b] = np.nanmedian(y)
            continue
        deg = 2 if (b - a) * hop_s >= cfg.trend_long_phrase_s else 1
        tt, yy = t[ok], y[ok]
        keep = np.ones(len(tt), bool)
        for _ in range(2):
            coef = np.polyfit(tt[keep] - t[0], yy[keep], deg)
            res = yy - np.polyval(coef, tt - t[0])
            mad = np.median(np.abs(res[keep] - np.median(res[keep]))) * 1.4826 + 1e-6
            new_keep = np.abs(res) <= 2.5 * mad + 0.5
            if new_keep.sum() < deg + 3:
                break
            keep = new_keep
        coef = np.polyfit(tt[keep] - t[0], yy[keep], deg)
        out[a:b] = np.polyval(coef, t - t[0])
    return out
