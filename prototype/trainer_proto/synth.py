"""시험용 합성 음성 (0단계 자동 시험 전용, 앱에는 들어가지 않는다).

간단한 음원-필터 합성기로 음절열을 만든다.
- 유성음: 배음 합성(1/h 크기) -> 포먼트 공명기 4개를 직렬로 통과
- 파열음: 막힘(무음) + 터짐 잡음 + 기식 잡음
- 마찰음: 대역 통과 잡음
화자(기본 피치, 포먼트 배율, 말 빠르기, 마이크 특성)를 바꿔 "다른 사람"을 흉내 낸다.
실제 말소리보다 훨씬 단순하므로, 이 시험을 통과해도 실제 녹음 검증은 따로 해야 한다.
"""

import copy
import json
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

VOWELS = {
    "a": (750, 1250, 2500, 3500),
    "i": (280, 2250, 2900, 3500),
    "u": (310, 870, 2250, 3500),
    "e": (450, 1900, 2550, 3500),
    "o": (450, 850, 2500, 3500),
    "ɯ": (330, 1400, 2400, 3500),
}
BANDWIDTHS = (80.0, 90.0, 120.0, 180.0)

CONSONANTS = {
    "m": dict(kind="nasal", dur=0.07, formants=(250, 1100, 2300, 3500), gain_db=-10),
    "n": dict(kind="nasal", dur=0.07, formants=(250, 1700, 2600, 3500), gain_db=-10),
    "l": dict(kind="approx", dur=0.06, formants=(350, 1100, 2700, 3500), gain_db=-6),
    "r": dict(kind="approx", dur=0.06, formants=(350, 1100, 1600, 3300), gain_db=-6),
    "p": dict(kind="stop", closure=0.07, band=(500, 1500), vot=0.05),
    "t": dict(kind="stop", closure=0.06, band=(3000, 6000), vot=0.05),
    "k": dict(kind="stop", closure=0.07, band=(1500, 3000), vot=0.055),
    "s": dict(kind="fric", dur=0.12, band=(4500, 7500), gain_db=-8),
    "S": dict(kind="fric", dur=0.12, band=(2500, 6000), gain_db=-8),
}


@dataclass(frozen=True)
class Speaker:
    f0: float = 115.0  # 기본 피치(Hz). 음절 피치는 이 값 기준 반음
    formant_scale: float = 1.0  # 성도가 짧으면 1보다 크다
    tempo: float = 1.0  # 길이 배율 (1.5면 1.5배 느리게)
    gain_db: float = 0.0
    tilt: float = 0.0  # 0–0.6, 클수록 고음이 약한 마이크
    noise_db: float = -60.0  # 말소리 대비 바닥 잡음
    jitter: float = 0.003
    breath: float = 0.015
    seed: int = 0


@dataclass
class Syl:
    onset: tuple = ()
    vowel: str = "a"
    dur: float = 0.15  # 모음 길이(초)
    pitch: tuple = ((0.0, 0.0), (1.0, 0.0))  # 모음 안 (상대 시간, 반음)
    gain_db: float = 0.0
    pause_after: float = 0.0  # 이 음절 뒤의 쉼(초)
    gap_before: float = 0.0  # 이 음절 앞의 짧은 무음(초, 말 빠르기와 무관)
    extra_vowels: tuple = ()  # 모음 삽입 흉내: 자음 번호 -> 그 자음 뒤에 짧은 모음


@dataclass
class Truth:
    syllables: list = field(default_factory=list)  # (시작, 끝) 초
    vowels: list = field(default_factory=list)
    pauses: list = field(default_factory=list)
    gaps: list = field(default_factory=list)
    duration: float = 0.0


def _resonator_sos(freqs, sr):
    sos = []
    for f, bw in zip(freqs, BANDWIDTHS):
        r = np.exp(-np.pi * bw / sr)
        c = 2 * r * np.cos(2 * np.pi * f / sr)
        g = 1 - c + r * r
        sos.append([g, 0.0, 0.0, 1.0, -c, r * r])
    return np.array(sos)


def render(sylls: list[Syl], spk: Speaker, sr: int = 16000) -> tuple[np.ndarray, Truth]:
    rng = np.random.default_rng(spk.seed)
    T = spk.tempo
    events = []  # (시작, 끝, 종류, 정보)
    truth = Truth()
    t = 0.25
    pitch_pts = []  # (절대 시간, 반음)
    for k, sy in enumerate(sylls):
        if sy.gap_before > 0:
            truth.gaps.append((t, t + sy.gap_before))
            t += sy.gap_before
        syl_start = t
        vf = VOWELS[sy.vowel]
        g = sy.gain_db
        for ci, c in enumerate(sy.onset):
            spec = CONSONANTS[c]
            if spec["kind"] in ("nasal", "approx"):
                d = spec["dur"] * T
                events.append((t, t + d, "voiced", dict(formants=spec["formants"], gain_db=g + spec["gain_db"])))
                t += d
            elif spec["kind"] == "stop":
                d = spec["closure"] * T
                events.append((t, t + d, "silence", {}))
                t += d
                events.append((t, t + 0.008, "burst", dict(band=spec["band"], gain_db=g - 8)))
                v = spec["vot"] * T
                events.append((t, t + v, "aspiration", dict(formants=vf, gain_db=g - 14)))
                t += v
            elif spec["kind"] == "fric":
                d = spec["dur"] * T
                events.append((t, t + d, "fric", dict(band=spec["band"], gain_db=g + spec["gain_db"])))
                t += d
            if ci in sy.extra_vowels:
                d = 0.07 * T
                events.append((t, t + d, "voiced", dict(formants=VOWELS["ɯ"], gain_db=g - 3)))
                pitch_pts.append((t + d / 2, sy.pitch[0][1]))
                t += d
        vd = sy.dur * T
        events.append((t, t + vd, "voiced", dict(formants=vf, gain_db=g)))
        truth.vowels.append((t, t + vd))
        for rel, st in sy.pitch:
            pitch_pts.append((t + rel * vd, st))
        t += vd
        truth.syllables.append((syl_start, t))
        if sy.pause_after > 0:
            p = sy.pause_after * T
            truth.pauses.append((t, t + p))
            t += p
    total = t + 0.3
    truth.duration = total
    n = int(total * sr)
    tt = np.arange(n) / sr

    # 트랙: 피치, 유성 크기, 기식 크기, 포먼트
    pts = sorted(pitch_pts)
    st = np.interp(tt, [p[0] for p in pts], [p[1] for p in pts])
    f0 = spk.f0 * 2 ** (st / 12)
    av = np.zeros(n)
    an = np.zeros(n)
    form = np.zeros((n, 4))
    form[:] = VOWELS["a"]
    extra = np.zeros(n)
    for a, b, kind, info in events:
        i0, i1 = int(a * sr), int(b * sr)
        if kind == "voiced":
            av[i0:i1] = 10 ** (info["gain_db"] / 20)
            form[i0:i1] = info["formants"]
        elif kind == "aspiration":
            an[i0:i1] = 10 ** (info["gain_db"] / 20)
            form[i0:i1] = info["formants"]
        elif kind in ("fric", "burst"):
            m = i1 - i0
            if m <= 0:
                continue
            sos = butter(4 if kind == "fric" else 2, info["band"], btype="band", fs=sr, output="sos")
            noise = sosfilt(sos, rng.standard_normal(m + 400))[400:]
            ramp = min(int(0.015 * sr), m // 2) if kind == "fric" else max(m // 4, 1)
            env = np.ones(m)
            env[:ramp] = np.linspace(0, 1, ramp)
            env[m - ramp :] = np.linspace(1, 0, ramp)
            noise = noise / (np.std(noise) + 1e-9) * 0.1 * 10 ** (info["gain_db"] / 20)
            extra[i0:i1] += noise * env
    # 쉼과 막힘 구간에도 포먼트가 갑자기 바뀌지 않게, 직전 값을 이어 준다
    has = (av > 0) | (an > 0)
    last = VOWELS["a"]
    for i in range(0, n, 80):
        blk = has[i : i + 80]
        if blk.any():
            last = form[i + int(np.argmax(blk))]
        else:
            form[i : i + 80] = last
    form = form * spk.formant_scale
    win = int(0.025 * sr)
    kern = np.ones(win) / win
    form = np.stack([np.convolve(form[:, j], kern, mode="same") for j in range(4)], axis=1)
    sm = np.ones(int(0.008 * sr)) / int(0.008 * sr)
    av = np.convolve(av, sm, mode="same")
    an = np.convolve(an, sm, mode="same")

    # 음원: 배음 합성 + 기식 잡음
    jit = np.convolve(rng.standard_normal(n), np.ones(160) / 160, mode="same") * spk.jitter * 12
    phase = 2 * np.pi * np.cumsum(f0 * (1 + jit)) / sr
    src = np.zeros(n)
    hmax = int(7000 / max(f0.min(), 40)) + 1
    for h in range(1, hmax + 1):
        mask = h * f0 < 7000
        src += np.where(mask, np.sin(h * phase) / h, 0.0)
    noise = rng.standard_normal(n)
    source = av * (src + spk.breath * noise * 4) + an * noise

    # 포먼트 필터 (5 ms 구간마다 계수를 바꾸고 상태는 이어 준다)
    y = np.zeros(n)
    zi = np.zeros((4, 2))
    blk = 80
    for i in range(0, n, blk):
        c = min(i + blk // 2, n - 1)
        sos = _resonator_sos(form[c], sr)
        y[i : i + blk], zi = sosfilt(sos, source[i : i + blk], zi=zi)
    voiced_rms = np.sqrt(np.mean(y[av > 0.5] ** 2)) if np.any(av > 0.5) else 1.0
    y = y / voiced_rms * 0.1 + extra
    if spk.tilt > 0:
        y = lfilter([1 - spk.tilt], [1, -spk.tilt], y)
    y = y * 10 ** (spk.gain_db / 20)
    y = y + rng.standard_normal(n) * 0.1 * 10 ** ((spk.gain_db + spk.noise_db) / 20)
    return y.astype(np.float32), truth


# ---------------------------------------------------------------- 시험 문장

def _tone(kind: int, decl: float = 0.0):
    pts = {
        1: ((0.0, 4.0), (1.0, 4.0)),
        2: ((0.0, -1.0), (0.3, -1.3), (1.0, 4.5)),
        3: ((0.0, -2.0), (0.5, -6.0), (1.0, -3.5)),
        4: ((0.0, 6.0), (1.0, -4.0)),
    }[kind]
    return tuple((r, s - decl) for r, s in pts)


def tonal_sentence() -> list[Syl]:
    """성조 언어를 흉내 낸 문장: 음절 길이가 고르고 음절마다 성조가 있다."""
    plan = [(("m",), "a", 1), (("S",), "i", 2), (("l",), "u", 3), (("k",), "a", 4),
            (("n",), "i", 2), (("t",), "a", 1), (("p",), "o", 3), (("s",), "e", 4)]
    out = []
    for k, (on, v, tn) in enumerate(plan):
        out.append(Syl(onset=on, vowel=v, dur=0.22 if k == len(plan) - 1 else 0.17,
                       pitch=_tone(tn, 0.3 * k), pause_after=0.3 if k == 3 else 0.0))
    return out


def stress_sentence() -> list[Syl]:
    """강세 언어를 흉내 낸 문장: 강세 음절은 길고 크고 높으며, 약한 음절은 짧다."""
    weak = dict(dur=0.08, gain_db=-3.0)
    return [
        Syl(("m",), "a", pitch=((0, 1.0), (1, 1.5)), **weak),
        Syl(("s",), "a", dur=0.20, gain_db=3.0, pitch=((0, 2.0), (0.4, 6.0), (1, 3.0))),
        Syl(("t",), "a", pitch=((0, 2.0), (1, 1.0)), **weak),
        Syl(("n",), "i", dur=0.10, gain_db=-2.0, pitch=((0, 1.0), (1, 0.5))),
        Syl(("l",), "a", dur=0.10, gain_db=-2.0, pitch=((0, 0.5), (1, 0.0)), pause_after=0.3),
        Syl(("s", "t", "r"), "a", dur=0.18, gain_db=3.0, pitch=((0, 1.0), (0.4, 4.5), (1, 2.0))),
        Syl(("k",), "o", dur=0.24, pitch=((0, 1.0), (1, 0.0))),
        Syl(("m",), "i", dur=0.12, gain_db=-2.0, pitch=((0, 0.0), (1, -4.0))),
    ]


NATIVE = Speaker(f0=115.0, seed=1)
SAME_SPEAKER = Speaker(f0=118.0, tempo=1.05, gain_db=-2.0, seed=2)
OTHER_SPEAKER = Speaker(f0=205.0, formant_scale=1.15, tempo=0.92, gain_db=-5.0, tilt=0.35,
                        noise_db=-50.0, jitter=0.004, breath=0.02, seed=3)


def _vary(sylls: list[Syl], seed: int) -> list[Syl]:
    """같은 문장을 다시 말할 때 생기는 자연스러운 차이."""
    rng = np.random.default_rng(seed)
    out = copy.deepcopy(sylls)
    for sy in out:
        sy.dur *= rng.uniform(0.9, 1.1)
        off = rng.uniform(-0.7, 0.7)
        sy.pitch = tuple((r, s + off) for r, s in sy.pitch)
        sy.gain_db += rng.uniform(-1.5, 1.5)
    return out


def _scale_pitch(sylls, factor):
    out = copy.deepcopy(sylls)
    for sy in out:
        sy.pitch = tuple((r, s * factor) for r, s in sy.pitch)
    return out


@dataclass
class Scenario:
    name: str
    sentence: str  # "tonal" 또는 "stress"
    description: str
    target: int | None = None  # 고친 음절 번호(0부터)
    speaker: Speaker = SAME_SPEAKER
    variation_seed: int | None = None  # 자연스러운 차이의 난수 씨앗. None이면 이름으로 정한다


def make_learner(sc: Scenario) -> list[Syl]:
    base = tonal_sentence() if sc.sentence == "tonal" else stress_sentence()
    seed = sc.variation_seed
    if seed is None:
        seed = zlib.crc32(f"{sc.sentence}/{sc.name}".encode()) % 1000
    s = _vary(base, seed=seed)
    k = sc.target
    n = sc.name
    if n in ("good", "good_other"):
        pass
    elif n == "flat":
        s = _scale_pitch(s, 0.25)
    elif n == "final_reversed":
        s[-1].pitch = ((0.0, -3.0), (1.0, 4.0))
    elif n == "tone_error":
        s[k].pitch = _tone(4, 0.3 * k)
    elif n == "substitution":
        s[k].vowel = {"a": "i", "i": "u", "u": "a", "e": "o", "o": "i"}[s[k].vowel]
    elif n == "deletion":
        s[k - 1].pause_after = s[k].pause_after
        del s[k]
    elif n == "insertion":
        s.insert(k + 1, Syl(("p",), "a", dur=0.14, pitch=s[k].pitch))
    elif n == "uniform_rhythm":
        # 강세 음절을 늘이지 않고 약한 음절을 줄이지 않는다: 모든 모음을 같은 길이로 말하는 습관
        for sy in s:
            sy.dur = 0.13
            sy.gain_db = 0.0
    elif n == "shortened_long":
        s[k].dur = 0.08
    elif n == "epenthesis":
        s[k].extra_vowels = (0, 1)
    elif n == "stress_shift":
        s[k - 1].dur, s[k].dur = 0.08, 0.20
        s[k - 1].gain_db, s[k].gain_db = -3.0, 3.0
        s[k - 1].pitch, s[k].pitch = ((0, 2.0), (1, 2.0)), ((0, 2.0), (0.4, 6.0), (1, 3.0))
    elif n == "missing_pause":
        for sy in s:
            sy.pause_after = 0.0
    elif n == "extra_pause":
        s[k].pause_after = 0.45
    elif n == "word_breaks":
        for i in range(1, len(s)):
            if s[i - 1].pause_after == 0.0:
                s[i].gap_before = 0.1
    elif n == "slow":
        pass  # 화자의 tempo로 처리
    elif n == "long_pauses":
        for sy in s:
            if sy.pause_after > 0:
                sy.pause_after = 1.2
    elif n == "different":
        s = [Syl(("k",), "u", pitch=((0, 2), (1, 0))), Syl(("s",), "o", pitch=((0, 0), (1, 3))),
             Syl(("p",), "i", pitch=((0, 3), (1, 1))), Syl(("m",), "e", pitch=((0, 1), (1, -1))),
             Syl(("t",), "u", pitch=((0, -1), (1, 2))), Syl(("S",), "o", pitch=((0, 2), (1, -3)))]
    else:
        raise ValueError(n)
    return s


def scenarios() -> list[Scenario]:
    slow = Speaker(f0=118.0, tempo=1.5, gain_db=-2.0, seed=4)
    common = [
        ("good", "잘 따라 한 녹음", None, SAME_SPEAKER),
        ("good_other", "다른 사람(다른 성별)이 잘 따라 한 녹음", None, OTHER_SPEAKER),
        ("flat", "억양을 평평하게 한 녹음", None, SAME_SPEAKER),
        ("final_reversed", "문장 끝 방향을 반대로 한 녹음", None, SAME_SPEAKER),
        ("missing_pause", "원어민이 쉬는 곳에서 쉬지 않은 녹음", 3, SAME_SPEAKER),
        ("slow", "천천히 말한 녹음", None, slow),
        ("long_pauses", "쉼만 길게 넣은 녹음", None, SAME_SPEAKER),
        ("different", "다른 문장을 말한 녹음", None, SAME_SPEAKER),
    ]
    out = []
    for sent in ("tonal", "stress"):
        for name, desc, tgt, spk in common:
            if name == "missing_pause":
                tgt = 3 if sent == "tonal" else 4
            out.append(Scenario(name, sent, desc, tgt, spk))
    out += [
        Scenario("tone_error", "tonal", "성조 하나를 틀린 녹음 (5번째 음절 2성 -> 4성)", 4),
        Scenario("substitution", "tonal", "소리 하나를 바꾼 녹음 (6번째 음절 모음)", 5),
        Scenario("deletion", "tonal", "음절 하나를 뺀 녹음 (7번째 음절)", 6),
        Scenario("insertion", "tonal", "음절 하나를 더한 녹음 (3번째 음절 뒤)", 2),
        Scenario("extra_pause", "tonal", "원어민이 쉬지 않는 곳에서 쉰 녹음 (6번째 음절 뒤)", 5),
        Scenario("substitution", "stress", "소리 하나를 바꾼 녹음 (4번째 음절 모음)", 3),
        Scenario("deletion", "stress", "음절 하나를 뺀 녹음 (3번째 음절)", 2),
        Scenario("insertion", "stress", "음절 하나를 더한 녹음 (4번째 음절 뒤)", 3),
        Scenario("uniform_rhythm", "stress", "모든 음절을 고른 길이로 말한 녹음", None),
        Scenario("shortened_long", "stress", "긴 음절을 짧게 말한 녹음 (7번째 음절)", 6),
        Scenario("epenthesis", "stress", "자음 사이에 모음을 넣은 녹음 (6번째 음절 str -> 스트르)", 5),
        Scenario("stress_shift", "stress", "강조 음절을 바꾼 녹음 (2번째 -> 3번째)", 2),
        Scenario("extra_pause", "stress", "원어민이 쉬지 않는 곳에서 쉰 녹음 (7번째 음절 뒤)", 6),
        Scenario("word_breaks", "stress", "음절마다 끊어 말한 녹음", None),
    ]
    return out


def render_native(sentence: str, sr: int = 16000):
    base = tonal_sentence() if sentence == "tonal" else stress_sentence()
    return render(base, NATIVE, sr)


def render_learner(sc: Scenario, sr: int = 16000):
    return render(make_learner(sc), sc.speaker, sr)


# ---------------------------------------------------------------- 시험 자료 내보내기

DEFAULT_TESTDATA_DIR = Path(__file__).resolve().parents[2] / "testdata" / "synthetic"


def _label(sy: Syl) -> str:
    """사람이 읽기 위한 음절 표기 (S = sh, ɯ = 삽입 모음)."""
    parts = []
    for i, c in enumerate(sy.onset):
        parts.append("sh" if c == "S" else c)
        if i in sy.extra_vowels:
            parts.append("ɯ")
    return "".join(parts) + sy.vowel


def _truth_entry(sylls: list[Syl], t: Truth, spk: Speaker, **meta) -> dict:
    def r(pairs):
        return [[round(a, 4), round(b, 4)] for a, b in pairs]

    d = dict(meta)
    d["syllable_labels"] = [_label(sy) for sy in sylls]
    d["speaker"] = {"f0_hz": spk.f0, "formant_scale": spk.formant_scale, "tempo": spk.tempo,
                    "gain_db": spk.gain_db, "tilt": spk.tilt, "noise_db": spk.noise_db, "seed": spk.seed}
    d.update(duration_s=round(t.duration, 4), syllables=r(t.syllables), vowels=r(t.vowels),
             pauses=r(t.pauses), gaps=r(t.gaps))
    return d


def export_testdata(out_dir=DEFAULT_TESTDATA_DIR, sr: int = 16000) -> list[Path]:
    """시험에 쓰는 합성 음성을 WAV로 쓰고, 참값(truth.json)과 평가 목록(manifest.json)을 남긴다."""
    from .fileio import write_audio

    out = Path(out_dir)
    files = {}
    cases = []
    written = []
    for sentence in ("tonal", "stress"):
        sylls = tonal_sentence() if sentence == "tonal" else stress_sentence()
        x, t = render(sylls, NATIVE, sr)
        rel = f"{sentence}/native.wav"
        (out / sentence).mkdir(parents=True, exist_ok=True)
        write_audio(out / rel, x, sr)
        written.append(out / rel)
        files[rel] = _truth_entry(sylls, t, NATIVE, sentence=sentence, role="native")
    for sc in scenarios():
        sylls = make_learner(sc)
        y, t = render(sylls, sc.speaker, sr)
        rel = f"{sc.sentence}/{sc.name}.wav"
        write_audio(out / rel, y, sr)
        written.append(out / rel)
        target = None if sc.target is None else sc.target + 1
        files[rel] = _truth_entry(sylls, t, sc.speaker, sentence=sc.sentence, role="learner",
                                  scenario=sc.name, description=sc.description, target_syllable=target)
        case = {"name": f"{sc.sentence}/{sc.name}", "native": f"{sc.sentence}/native.wav", "learner": rel,
                "tonal": sc.sentence == "tonal", "scenario": sc.name}
        if target is not None:
            case["target_syllable"] = target
        cases.append(case)
    (out / "manifest.json").write_text(_dump({"cases": cases}), encoding="utf-8")
    (out / "truth.json").write_text(_dump({"sample_rate": sr, "files": files}), encoding="utf-8")
    return written


def _dump(obj) -> str:
    """사람이 읽기 쉬운 JSON: 숫자만 든 목록은 한 줄로 쓴다."""
    s = json.dumps(obj, ensure_ascii=False, indent=2)
    s = re.sub(r"\[\s+([-0-9.eE,\s]+?)\s+\]",
               lambda m: "[" + ", ".join(v.strip() for v in m.group(1).split(",")) + "]", s)
    return s + "\n"
