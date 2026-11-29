"""사용자 녹음을 원어민 구간과 비교한다 (설계 9장, 11장 compare).

입력은 원어민 분석 결과, 사용자 오디오, 표시 설정(성조 언어 여부)뿐이다(C2).
"""

from dataclasses import asdict, dataclass, field

import numpy as np

from .align import Alignment, align, path_anomalies, ref_to_user_map, user_to_ref_map
from .analysis import Analysis, analyze
from .config import Config
from .features import moving_average
from .segments import trend_line


@dataclass
class Flag:
    kind: str  # 판정 종류 (아래 KINDS)
    message: str  # 사용자에게 보여 줄 문구
    syllable: int | None = None  # 원어민 음절 번호(0부터). 문장 전체 판정이면 None
    ref_time: tuple | None = None  # 원어민 쪽 시간(초)
    user_time: tuple | None = None  # 사용자 쪽 시간(초), 번갈아 듣기에 쓴다
    detail: dict = field(default_factory=dict)


KINDS = {
    "intonation_range": "억양: 높낮이 폭",
    "intonation_shape": "억양: 흐름의 모양",
    "final_direction": "억양: 문장 끝 방향",
    "tone": "성조",
    "diff": "발음 차이",
    "extra_sound": "더해진 소리",
    "missing_sound": "빠진 소리",
    "length": "음절 길이",
    "rhythm_contrast": "리듬 대비",
    "epenthesis": "모음 삽입",
    "speed": "말 속도",
    "stress_position": "강조 위치",
    "stress_pattern": "강약 패턴",
    "missing_pause": "빠진 쉼",
    "extra_pause": "더해진 쉼",
    "pause_length": "쉼 길이",
    "linking": "이어 말하기",
}


@dataclass
class CompareOptions:
    tonal: bool = False  # 성조 비교를 켠다


@dataclass
class CompareResult:
    ok: bool
    failure: str | None = None  # "quality" 또는 "alignment"
    messages: list = field(default_factory=list)  # 실패했을 때의 안내
    quality: dict = field(default_factory=dict)
    alignment: dict = field(default_factory=dict)
    intonation: dict = field(default_factory=dict)
    syllables: list = field(default_factory=list)
    rhythm: dict = field(default_factory=dict)
    stress: dict = field(default_factory=dict)
    pauses: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)
    # 그림과 번갈아 듣기용 내부 자료 (JSON에는 넣지 않는다)
    ref: Analysis | None = None
    usr: Analysis | None = None
    al: Alignment | None = None
    curves: dict = field(default_factory=dict)

    def flags_of(self, kind: str) -> list:
        return [f for f in self.flags if f.kind == kind]

    def to_json(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k not in ("ref", "usr", "al", "curves")}
        return _jsonable(d)


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ---------------------------------------------------------------- 공통 도구

def _map_values_to_ref(al: Alignment, values: np.ndarray, n_ref: int) -> np.ndarray:
    """사용자 프레임 값을 정렬 경로를 따라 원어민 시간축으로 옮긴다 (NaN은 건너뛴다)."""
    v = values[al.path_j]
    ok = ~np.isnan(v)
    num = np.bincount(al.path_i[ok], weights=v[ok], minlength=n_ref)[:n_ref]
    den = np.bincount(al.path_i[ok], minlength=n_ref)[:n_ref]
    out = np.full(n_ref, np.nan)
    out[den > 0] = num[den > 0] / den[den > 0]
    return out


def _pitch_range(st: np.ndarray, region) -> float:
    v = st[region[0] : region[1]]
    v = v[~np.isnan(v)]
    if len(v) < 10:
        return float("nan")
    p10, p90 = np.percentile(v, [10, 90])
    return float(p90 - p10)


def _slope_st_per_s(st: np.ndarray, a: int, b: int, hop_s: float) -> float:
    y = st[a:b]
    ok = ~np.isnan(y)
    if ok.sum() < 4:
        return float("nan")
    t = np.arange(a, b)[ok] * hop_s
    return float(np.polyfit(t, y[ok], 1)[0])


def _direction(slope: float, thr: float) -> str | None:
    if np.isnan(slope):
        return None
    return "rise" if slope > thr else "fall" if slope < -thr else "flat"


def _zscores(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    ok = ~np.isnan(v)
    out = np.zeros_like(v)
    if ok.sum() >= 2:
        sd = v[ok].std()
        out[ok] = (v[ok] - v[ok].mean()) / (sd if sd > 1e-9 else 1.0)
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() < 1e-9 or rb.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _npvi(durs: list[float]) -> float:
    if len(durs) < 2:
        return float("nan")
    d = np.asarray(durs, float)
    pair = np.abs(d[1:] - d[:-1]) / ((d[1:] + d[:-1]) / 2)
    return float(100 * pair.mean())


def _syl_label(k: int) -> str:
    return f"{k + 1}번째 음절"


# ---------------------------------------------------------------- 비교

def compare(ref: Analysis, user_audio: np.ndarray, options: CompareOptions, cfg: Config) -> CompareResult:
    usr = analyze(user_audio, cfg, reference=False, ref_speech_frames=ref.speech_frames)
    res = CompareResult(ok=True, ref=ref, usr=usr)
    res.quality = asdict(usr.quality)
    if not usr.quality.ok:
        res.ok, res.failure, res.messages = False, "quality", list(usr.quality.messages)
        return res

    al = align(ref, usr, cfg)
    if al is None or al.cost_ratio > cfg.max_cost_ratio:
        res.ok, res.failure = False, "alignment"
        res.messages = ["원어민 구간과 같은 문장을 말했는지 확인하고 다시 녹음해 주세요."]
        if al is not None:
            res.alignment = {"alpha": al.alpha, "cost_ratio": al.cost_ratio, "tempo": al.tempo}
        res.al = al
        return res
    res.al = al
    res.alignment = {"alpha": al.alpha, "cost_ratio": al.cost_ratio, "tempo": al.tempo}

    hop_s = ref.hop_s
    r2u = ref_to_user_map(al, ref.n_frames, usr.n_frames)
    u2r = user_to_ref_map(al, ref.n_frames, usr.n_frames)

    def user_span(s, e):
        a = int(round(r2u[s]))
        b = int(round(r2u[min(e, ref.n_frames - 1)]))
        # 말소리 구간의 처음과 끝은 정렬의 끝점이 조금 자유로우므로 사용자 쪽 끝에 맞춘다
        if s <= ref.region[0]:
            a = usr.region[0]
        if e >= ref.region[1]:
            b = usr.region[1]
        return a, max(b, a + 1)

    def to_s(span):
        return (round(span[0] * hop_s, 3), round(span[1] * hop_s, 3))

    def syl_at(frame):
        for k, (s, e) in enumerate(ref.syllables):
            if s <= frame < e:
                return k
        if not ref.syllables:
            return None
        mids = [(s + e) / 2 for s, e in ref.syllables]
        return int(np.argmin([abs(frame - m) for m in mids]))

    sylls = [{"index": k, "ref_time": to_s((s, e)), "user_time": to_s(user_span(s, e))}
             for k, (s, e) in enumerate(ref.syllables)]
    res.syllables = sylls
    flags = res.flags

    # 사용자 추세선은 원어민의 구(쉼으로 나뉜 단위)를 옮긴 구간마다 다시 구한다.
    # 사용자가 쉼을 빼거나 더해도 추세선이 같은 단위로 비교되게 하기 위해서다 (쉼은 9.6에서 따로 본다).
    usr.spans = [(int(round(r2u[a])), int(round(r2u[min(b, ref.n_frames - 1)])) + 1) for a, b in ref.spans]
    usr.trend = trend_line(usr.st, usr.spans, cfg)

    usr_st_on_ref = _map_values_to_ref(al, usr.st, ref.n_frames)
    usr_trend_on_ref = _map_values_to_ref(al, usr.trend, ref.n_frames)
    res.curves = {"usr_st_on_ref": usr_st_on_ref, "usr_trend_on_ref": usr_trend_on_ref,
                  "r2u": r2u, "u2r": u2r}

    _intonation(res, ref, usr, options, cfg, usr_st_on_ref, usr_trend_on_ref, user_span, to_s)
    if options.tonal:
        _tones(res, ref, usr, cfg, user_span, to_s)
    _diff_map(res, ref, usr, al, cfg, user_span, to_s, syl_at)
    _rhythm(res, ref, usr, cfg, user_span, to_s)
    _stress(res, ref, usr, options, cfg, user_span, to_s)
    _pauses(res, ref, usr, al, cfg, r2u, to_s, syl_at)
    flags.sort(key=lambda f: (f.ref_time[0] if f.ref_time else -1.0))
    return res


def _intonation(res, ref, usr, options, cfg, usr_st_on_ref, usr_trend_on_ref, user_span, to_s):
    hop_s = ref.hop_s
    rng_ref = _pitch_range(ref.st, ref.region)
    rng_usr = _pitch_range(usr.st, usr.region)
    ratio = rng_usr / rng_ref if rng_ref > 0 else float("nan")
    if options.tonal:
        a, b = ref.trend, usr_trend_on_ref
    else:
        a, b = moving_average(ref.st, 5), moving_average(usr_st_on_ref, 5)
    ok = ~np.isnan(a) & ~np.isnan(b)
    corr = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() >= 20 else float("nan")

    final = {}
    if ref.syllables:
        s, e = ref.syllables[-1]
        us_, ue = user_span(s, e)
        sl_r = _slope_st_per_s(ref.st, s, e, hop_s)
        sl_u = _slope_st_per_s(usr.st, us_, ue, hop_s)
        d_r = _direction(sl_r, cfg.final_slope_st_per_s)
        d_u = _direction(sl_u, cfg.final_slope_st_per_s)
        final = {"ref_slope": sl_r, "user_slope": sl_u, "ref": d_r, "user": d_u}
        if d_r and d_u and d_r != d_u:
            ref_word = {"rise": "끝을 올리는데", "fall": "끝을 내리는데", "flat": "끝을 평평하게 맺는데"}[d_r]
            usr_word = {"rise": "올렸어요", "fall": "내렸어요", "flat": "평평하게 맺었어요"}[d_u]
            res.flags.append(Flag("final_direction", f"원어민은 문장 {ref_word} {usr_word}.",
                                  len(ref.syllables) - 1, to_s((s, e)), to_s((us_, ue)), final))
    res.intonation = {"range_ref_st": rng_ref, "range_user_st": rng_usr, "range_ratio": ratio,
                      "shape_corr": corr, "final": final}
    if not np.isnan(ratio):
        if ratio < cfg.min_range_ratio:
            res.flags.append(Flag("intonation_range",
                                  f"높낮이 폭이 원어민의 {ratio:.0%}예요. 더 크게 오르내려 보세요.",
                                  detail={"ratio": ratio}))
        elif ratio > cfg.max_range_ratio:
            res.flags.append(Flag("intonation_range",
                                  f"높낮이 폭이 원어민의 {ratio:.0%}로 더 커요.", detail={"ratio": ratio}))
    if not np.isnan(corr) and corr < cfg.min_shape_corr:
        res.flags.append(Flag("intonation_shape", "전체 높낮이 흐름이 원어민과 달라요.",
                              detail={"corr": corr}))


def _tone_shape(st, trend, rng, a, b, cfg):
    """음절 안 국소 피치의 2차 근사: 높이(평균), 변화량(끝-시작), 곡률.

    추세선은 음절 안 평균값 하나만 뺀다. 짧은 구에 맞춘 추세선의 기울기가
    음절 안 움직임(성조)을 흐리지 않게 하기 위해서다.
    """
    tr = trend[a:b]
    if np.all(np.isnan(tr)):
        return None
    y = (st[a:b] - np.nanmean(tr)) / rng
    ok = ~np.isnan(y)
    if ok.sum() < cfg.tone_min_voiced_frames or ok.mean() < cfg.tone_min_voiced_frac:
        return None
    tau = (np.arange(b - a)[ok] + 0.5) / (b - a)
    tau = (tau - tau.min()) / max(tau.max() - tau.min(), 1e-6)
    c2, c1, c0 = np.polyfit(tau, y[ok], 2)
    return {"height": c0 + c1 / 2 + c2 / 3, "change": c1 + c2, "curv": 2 * c2}


def _tones(res, ref, usr, cfg, user_span, to_s):
    rng_r = _pitch_range(ref.st, ref.region)
    rng_u = _pitch_range(usr.st, usr.region)
    if not (rng_r > 0 and rng_u > 0):
        return
    for k, (s, e) in enumerate(ref.syllables):
        us_, ue = user_span(s, e)
        r = _tone_shape(ref.st, ref.trend, rng_r, s, e, cfg)
        u = _tone_shape(usr.st, usr.trend, rng_u, us_, ue, cfg)
        info = res.syllables[k]
        if r is None or u is None:
            info["tone"] = "undetermined"
            continue
        info["tone"] = {"ref": r, "user": u}
        reasons = []
        cr, cu = r["change"], u["change"]
        if abs(cr) >= cfg.tone_dir_min:
            if np.sign(cu) != np.sign(cr) and abs(cu) >= cfg.tone_dir_opposite_min:
                reasons.append("원어민은 " + ("올라가는데 내려갔어요" if cr > 0 else "내려가는데 올라갔어요"))
            elif abs(cu) < cfg.tone_dir_small_frac * abs(cr):
                reasons.append("원어민보다 " + ("덜 올라가요" if cr > 0 else "덜 내려가요"))
        elif abs(cr) < cfg.tone_level_max and abs(cu) >= cfg.tone_level_moving_min:
            reasons.append("원어민은 평평한데 " + ("올라갔어요" if cu > 0 else "내려갔어요"))
        dh = u["height"] - r["height"]
        if abs(dh) >= cfg.tone_height_diff:
            reasons.append("더 낮게 말해 보세요" if dh > 0 else "더 높게 말해 보세요")
        kr, ku = r["curv"], u["curv"]
        if abs(kr) >= cfg.tone_curv_min and (np.sign(ku) != np.sign(kr) or abs(ku) < cfg.tone_curv_small_frac * abs(kr)):
            reasons.append("내려갔다 올라오는 꺾임이 없어요" if kr > 0 else "올라갔다 내려오는 꺾임이 없어요")
        if reasons:
            res.flags.append(Flag("tone", f"{_syl_label(k)}: " + ", ".join(reasons) + ".", k,
                                  to_s((s, e)), to_s((us_, ue)), {"ref": r, "user": u}))


def _diff_map(res, ref, usr, al, cfg, user_span, to_s, syl_at):
    d_path = np.linalg.norm(al.ref_static[al.path_i] - al.user_static[al.path_j], axis=1)
    num = np.bincount(al.path_i, weights=d_path, minlength=ref.n_frames)[: ref.n_frames]
    den = np.bincount(al.path_i, minlength=ref.n_frames)[: ref.n_frames]
    frame_d = np.full(ref.n_frames, np.nan)
    frame_d[den > 0] = num[den > 0] / den[den > 0]
    frame_d = moving_average(frame_d, cfg.diff_smooth_frames)
    rs, re_ = ref.region
    us, ue = usr.region
    rng = np.random.default_rng(1)
    ia = rng.integers(rs, re_, 4000)
    ja = rng.integers(us, ue, 4000)
    keep = ~ref.silence[ia] & ~usr.silence[ja]
    baseline = float(np.linalg.norm(al.ref_static[ia[keep]] - al.user_static[ja[keep]], axis=1).mean())
    res.curves["diff_ratio"] = frame_d / baseline
    ratios = []
    for s, e in ref.syllables:
        sel = np.arange(s, e)
        sel = sel[~ref.silence[sel] & ~np.isnan(frame_d[sel])]
        ratios.append(float(frame_d[sel].mean() / baseline) if len(sel) else float("nan"))
    r = np.asarray(ratios)
    ok = ~np.isnan(r)
    if ok.sum() >= 3:
        med = np.median(r[ok])
        mad = max(1.4826 * np.median(np.abs(r[ok] - med)), 0.05)
        z = (r - med) / mad
    else:
        z = np.zeros_like(r)
    for k, (s, e) in enumerate(ref.syllables):
        res.syllables[k]["diff_ratio"] = r[k]
        res.syllables[k]["diff_z"] = z[k]
        if ok[k] and z[k] >= cfg.diff_z_min and r[k] >= cfg.diff_ratio_min:
            res.flags.append(Flag("diff", f"{_syl_label(k)}이 원어민과 다르게 들려요. 번갈아 들어 보세요.",
                                  k, to_s((s, e)), to_s(user_span(s, e)), {"ratio": r[k], "z": z[k]}))
    anomalies = []
    for an in path_anomalies(al, cfg):
        if an.side == "user":
            sil = usr.silence[an.user_span[0] : an.user_span[1]].mean()
            if sil >= cfg.anomaly_silence_frac:
                continue  # 쉼 문제 (9.6에서 다룬다)
            k = syl_at((an.ref_span[0] + an.ref_span[1]) // 2)
            msg = f"{_syl_label(k)} 근처에 원어민에게 없는 소리가 더해졌거나 소리를 너무 길게 끌었어요."
            kind = "extra_sound"
        else:
            sil = ref.silence[an.ref_span[0] : an.ref_span[1]].mean()
            if sil >= cfg.anomaly_silence_frac:
                continue
            k = syl_at((an.ref_span[0] + an.ref_span[1]) // 2)
            msg = f"{_syl_label(k)} 근처에서 소리가 빠졌거나 너무 짧게 냈어요."
            kind = "missing_sound"
        anomalies.append({"kind": kind, "ref_time": to_s(an.ref_span), "user_time": to_s(an.user_span),
                          "excess_s": an.excess_frames * ref.hop_s})
        res.flags.append(Flag(kind, msg, k, to_s(an.ref_span), to_s(an.user_span),
                              {"excess_s": an.excess_frames * ref.hop_s}))
    res.alignment["anomalies"] = anomalies
    res.alignment["diff_baseline"] = baseline


def _span_frames_without_pauses(a: Analysis, s: int, e: int) -> int:
    n = e - s
    for p0, p1 in a.pauses:
        n -= max(0, min(e, p1) - max(s, p0))
    return max(n, 1)


def _vocalic_frames(a: Analysis, s: int, e: int, cfg: Config) -> int:
    """음절 [s, e) 안의 모음 구간 길이(프레임).

    가장 큰 유성 프레임에서 시작해, 유성이고 음량이 그보다 vocalic_drop_db 이내인 프레임을
    양옆으로 이어 붙인다. 비음이나 유음 같은 약한 유성 자음은 대개 여기서 빠진다.
    """
    if e <= s:
        return 0
    voiced = ~np.isnan(a.f0[s:e])
    if not voiced.any():
        return 0
    inten = a.intensity[s:e]
    p = int(np.argmax(np.where(voiced, inten, -np.inf)))
    thr = inten[p] - cfg.vocalic_drop_db
    lo = hi = p
    while lo > 0 and voiced[lo - 1] and inten[lo - 1] >= thr:
        lo -= 1
    while hi < len(inten) - 1 and voiced[hi + 1] and inten[hi + 1] >= thr:
        hi += 1
    return hi - lo + 1


def _rhythm(res, ref, usr, cfg, user_span, to_s):
    if not ref.syllables:
        return
    d_ref = np.array([_span_frames_without_pauses(ref, s, e) for s, e in ref.syllables], float)
    spans_u = [user_span(s, e) for s, e in ref.syllables]
    d_usr = np.array([_span_frames_without_pauses(usr, a, b) for a, b in spans_u], float)
    rel_r, rel_u = d_ref / d_ref.sum(), d_usr / d_usr.sum()
    q = rel_u / rel_r
    for k, (s, e) in enumerate(ref.syllables):
        info = res.syllables[k]
        info["dur_ref_s"] = d_ref[k] * ref.hop_s
        info["dur_user_s"] = d_usr[k] * ref.hop_s
        info["rel_len_ratio"] = q[k]
        if q[k] >= cfg.length_ratio_long:
            res.flags.append(Flag("length", f"{_syl_label(k)}을 원어민보다 길게 말했어요.", k,
                                  to_s((s, e)), to_s(spans_u[k]), {"ratio": q[k]}))
        elif q[k] <= cfg.length_ratio_short:
            res.flags.append(Flag("length", f"{_syl_label(k)}을 더 길게 말해 보세요.", k,
                                  to_s((s, e)), to_s(spans_u[k]), {"ratio": q[k]}))
        nuc = [n for n in usr.nuclei if spans_u[k][0] <= n < spans_u[k][1]]
        info["user_nuclei"] = len(nuc)
        if len(nuc) >= 2:
            res.flags.append(Flag("epenthesis", f"{_syl_label(k)}에 모음이 더 들어간 것 같아요.", k,
                                  to_s((s, e)), to_s(spans_u[k]), {"nuclei": len(nuc)}))
    # 리듬 대비는 음절 중심(모음) 구간의 길이로 계산한다 (nPVI-V). 음절 전체 길이는
    # 자음 수에 따라 달라져서 강세 음절의 늘임과 약한 음절의 줄임이 잘 드러나지 않는다.
    v_ref = np.array([_vocalic_frames(ref, s, e, cfg) for s, e in ref.syllables], float)
    v_usr = np.array([_vocalic_frames(usr, a, b, cfg) for a, b in spans_u], float)
    for k in range(len(ref.syllables)):
        res.syllables[k]["vowel_ref_s"] = v_ref[k] * ref.hop_s
        res.syllables[k]["vowel_user_s"] = v_usr[k] * ref.hop_s
    pv_r, pv_u = [], []
    for ph in ref.phrases:
        ph = [k for k in ph if v_ref[k] > 0 and v_usr[k] > 0]
        if len(ph) >= 2:
            pv_r.append(_npvi([v_ref[k] for k in ph]))
            pv_u.append(_npvi([v_usr[k] for k in ph]))
    npvi_r = float(np.nanmean(pv_r)) if pv_r else float("nan")
    npvi_u = float(np.nanmean(pv_u)) if pv_u else float("nan")
    ratio = npvi_u / npvi_r if npvi_r > 0 else float("nan")
    overall = ref.speech_frames / max(usr.speech_frames, 1)
    artic = (ref.speech_frames - ref.pause_frames) / max(usr.speech_frames - usr.pause_frames, 1)
    res.rhythm = {"npvi_ref": npvi_r, "npvi_user": npvi_u, "npvi_ratio": ratio,
                  "speed_overall": overall, "speed_articulation": artic}
    if not np.isnan(ratio) and len(ref.syllables) >= 3:
        # 음절 길이가 원래 고른 언어는 원어민 nPVI가 작아서 비율이 크게 흔들린다. 절대 차이도 함께 본다.
        diff = npvi_u - npvi_r
        if ratio < cfg.npvi_ratio_low and -diff >= cfg.npvi_min_diff:
            res.flags.append(Flag("rhythm_contrast", "음절 길이가 원어민보다 고르게 나와요. "
                                  "강한 음절은 더 길게, 약한 음절은 더 짧게 말해 보세요.",
                                  detail={"ratio": ratio, "diff": diff}))
        elif ratio > cfg.npvi_ratio_high and diff >= cfg.npvi_min_diff:
            res.flags.append(Flag("rhythm_contrast", "음절 길이 차이가 원어민보다 커요.",
                                  detail={"ratio": ratio, "diff": diff}))
    msg = f"전체 속도는 원어민의 {overall:.2f}배, 조음 속도는 {artic:.2f}배예요."
    if overall < cfg.speed_slow:
        msg += " 쉼을 줄이면 원어민 속도에 가까워져요." if artic >= 0.9 else " 말 자체를 조금 더 빠르게 해 보세요."
    elif overall > cfg.speed_fast:
        msg += " 원어민보다 빨라요."
    res.flags.append(Flag("speed", msg, detail={"overall": overall, "articulation": artic}))


def _stress(res, ref, usr, options, cfg, user_span, to_s):
    n = len(ref.syllables)
    if n < 3:
        return
    w = cfg.stress_weights_tonal if options.tonal else cfg.stress_weights

    def features(a: Analysis, spans):
        loud, dur, pitch = [], [], []
        for s, e in spans:
            loud.append(float(a.smooth_db[s:e].max()) if e > s else float("nan"))
            dur.append(float(_span_frames_without_pauses(a, s, e)))
            local = a.st[s:e] - a.trend[s:e]
            pitch.append(float(np.nanmax(local)) if np.any(~np.isnan(local)) else float("nan"))
        p = np.array(pitch)
        p = np.where(np.isnan(p), np.nanmean(p) if np.any(~np.isnan(p)) else 0.0, p)
        return w[0] * _zscores(loud) + w[1] * _zscores(dur) + w[2] * _zscores(p)

    spans_u = [user_span(s, e) for s, e in ref.syllables]
    P_r = features(ref, ref.syllables)
    P_u = features(usr, spans_u)
    for k in range(n):
        res.syllables[k]["prominence_ref"] = float(P_r[k])
        res.syllables[k]["prominence_user"] = float(P_u[k])
    positions = []
    for ph in ref.phrases:
        if len(ph) < 3:
            continue
        order = sorted(ph, key=lambda k: -P_r[k])
        top_r, second = order[0], order[1]
        top_u = max(ph, key=lambda k: P_u[k])
        margin = float(P_r[top_r] - P_r[second])
        user_margin = float(P_u[top_u] - P_u[top_r])
        positions.append({"phrase": ph, "ref_top": top_r, "user_top": top_u, "margin": margin,
                          "user_margin": user_margin})
        if top_u != top_r and margin >= cfg.stress_margin and user_margin >= cfg.stress_user_margin:
            s, e = ref.syllables[top_r]
            res.flags.append(Flag("stress_position",
                                  f"원어민은 {_syl_label(top_r)}을 가장 강하게 말하는데, "
                                  f"{_syl_label(top_u)}을 가장 강하게 말했어요.",
                                  top_r, to_s((s, e)), to_s(spans_u[top_r]),
                                  {"ref_top": top_r, "user_top": top_u}))
    rho = _spearman(P_r, P_u) if n >= cfg.stress_min_syllables_rho else float("nan")
    res.stress = {"positions": positions, "rho": rho}
    if not np.isnan(rho) and rho < cfg.stress_min_rho:
        res.flags.append(Flag("stress_pattern", "강하게, 약하게 말하는 음절이 원어민과 달라요.",
                              detail={"rho": rho}))


def _pauses(res, ref, usr, al, cfg, r2u, to_s, syl_at):
    tol = cfg.pause_match_tol_frames
    speed = ref.speech_frames / max(usr.speech_frames, 1)

    def user_pause_on_ref(a, b):
        sel = (al.path_j >= a) & (al.path_j < b)
        if sel.any():
            return int(al.path_i[sel].min()), int(al.path_i[sel].max()) + 1
        u2r = res.curves["u2r"]
        return int(u2r[a]), int(u2r[min(b, len(u2r) - 1)]) + 1

    mapped = [user_pause_on_ref(a, b) for a, b in usr.pauses]
    used = set()
    info = []
    for a, b in ref.pauses:
        match = None
        for j, (ma, mb) in enumerate(mapped):
            if j not in used and ma < b + tol and mb > a - tol:
                match = j
                break
        k = syl_at(a - 1)
        if match is None:
            res.flags.append(Flag("missing_pause", f"{_syl_label(k)} 뒤에서 한 번 끊어 말해 보세요.", k,
                                  to_s((a, b)), to_s((int(r2u[a]), int(r2u[min(b, len(r2u) - 1)])))))
            info.append({"ref": to_s((a, b)), "user": None})
            continue
        used.add(match)
        ua, ub = usr.pauses[match]
        ratio = (ub - ua) * speed / (b - a)
        info.append({"ref": to_s((a, b)), "user": to_s((ua, ub)), "len_ratio": ratio})
        lo, hi = cfg.pause_len_ratio_range
        if ratio < lo or ratio > hi:
            word = "조금 더 길게" if ratio < lo else "조금 더 짧게"
            res.flags.append(Flag("pause_length", f"{_syl_label(k)} 뒤의 쉼을 {word} 해 보세요.", k,
                                  to_s((a, b)), to_s((ua, ub)), {"ratio": ratio}))
    extra = []
    for j, (ua, ub) in enumerate(usr.pauses):
        if j in used:
            continue
        ma, mb = mapped[j]
        k = syl_at(max(ma - 1, 0))
        extra.append({"user": to_s((ua, ub)), "ref_pos": to_s((ma, mb))})
        res.flags.append(Flag("extra_pause", f"원어민은 {_syl_label(k)} 근처에서 쉬지 않아요.", k,
                              to_s((ma, mb)), to_s((ua, ub))))
    links = []
    m = cfg.linking_margin_frames
    for ua, ub in usr.breaks:
        ma, mb = user_pause_on_ref(ua, ub)
        lo, hi = max(ma - m, 0), min(mb + m, ref.n_frames)
        if ref.silence[lo:hi].any():
            continue  # 원어민도 끊기는 곳 (예: 파열음을 내기 전 막히는 구간)
        k = syl_at(ma)
        s, e = ref.syllables[k] if k is not None else (ma, mb)
        nxt = k + 1 if (k is not None and ma - s > (e - s) / 2 and k + 1 < len(ref.syllables)) else k
        left = nxt - 1 if nxt is not None and nxt > 0 else nxt
        links.append({"user": to_s((ua, ub)), "ref_pos": to_s((ma, mb))})
        res.flags.append(Flag("linking", f"{_syl_label(left)}과 {_syl_label(nxt)} 사이를 끊지 말고 이어서 말해 보세요."
                              if left != nxt else f"{_syl_label(nxt)} 근처를 끊지 말고 이어서 말해 보세요.",
                              nxt, to_s((ma, mb)), to_s((ua, ub))))
    res.pauses = {"ref_pauses": info, "extra": extra, "linking": links, "speed_overall": speed}
