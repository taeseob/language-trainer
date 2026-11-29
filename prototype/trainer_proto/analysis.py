"""한 녹음의 분석 결과 (원어민 구간과 사용자 녹음 공통, 설계 5장과 7장)."""

from dataclasses import dataclass

import numpy as np

from .audio import QualityReport, check_quality, normalize
from .config import Config
from .features import cmvn, frame_count, intensity_db, mfcc_from_power, power_spectrogram
from .pitch import to_semitones, track_pitch
from .segments import (find_nuclei, pauses_and_breaks, phrase_spans, phrases_from_syllables,
                       silence_mask, speech_region, syllables_from_nuclei, trend_line)


@dataclass
class Analysis:
    cfg: Config
    x: np.ndarray  # 정규화된 신호
    n_frames: int
    intensity: np.ndarray  # 25 ms 창 음량(dB)
    smooth_db: np.ndarray  # 64 ms 창 음량(dB), 음절 찾기용
    silence: np.ndarray
    region: tuple  # 말소리 구간 [시작, 끝) 프레임
    pauses: list
    breaks: list
    f0: np.ndarray
    vprob: np.ndarray
    st: np.ndarray  # 반음, 그 녹음의 피치 중앙값 = 0
    f0_ref: float
    power: np.ndarray  # MFCC를 다른 VTLN 배율로 다시 구할 때 쓴다
    mfcc: np.ndarray  # alpha = 1, CMVN 전
    nuclei: list
    syllables: list  # 원어민 구간만. 사용자 녹음은 원어민 경계를 옮겨 쓴다
    phrases: list
    spans: list
    trend: np.ndarray
    quality: QualityReport
    is_reference: bool

    @property
    def hop_s(self) -> float:
        return self.cfg.hop / self.cfg.sr

    @property
    def times(self) -> np.ndarray:
        return np.arange(self.n_frames) * self.hop_s

    @property
    def speech_frames(self) -> int:
        return self.region[1] - self.region[0]

    @property
    def pause_frames(self) -> int:
        return sum(b - a for a, b in self.pauses)


def analyze(x_raw: np.ndarray, cfg: Config, reference: bool,
            ref_speech_frames: int | None = None) -> Analysis:
    x = normalize(x_raw, cfg)
    n = frame_count(len(x), cfg.hop)
    inten = intensity_db(x, cfg.intensity_win, cfg.hop, n)
    smooth = intensity_db(x, cfg.syllable_intensity_win, cfg.hop, n)
    silence = silence_mask(inten, cfg)
    region = speech_region(silence)
    # 품질 검사는 정규화 전의 원래 음량으로 한다. 길이 비율은 사용자 녹음에만 본다.
    quality = check_quality(x_raw, cfg, region[1] - region[0], None if reference else ref_speech_frames)
    pauses, breaks = pauses_and_breaks(silence, region, cfg)
    f0, vprob = track_pitch(x, cfg, n, silence)
    st, f0_ref = to_semitones(f0)
    power = power_spectrogram(x, cfg, n)
    mfcc = mfcc_from_power(power, cfg)
    nuclei = find_nuclei(smooth, ~np.isnan(f0), region, smooth.max() - cfg.silence_db_below_max, cfg,
                         spec=cmvn(mfcc, ~silence))
    sylls = syllables_from_nuclei(nuclei, smooth, region, pauses) if reference else []
    spans = phrase_spans(region, pauses)
    trend = trend_line(st, spans, cfg)
    return Analysis(cfg=cfg, x=x, n_frames=n, intensity=inten, smooth_db=smooth, silence=silence,
                    region=region, pauses=pauses, breaks=breaks, f0=f0, vprob=vprob, st=st,
                    f0_ref=f0_ref, power=power, mfcc=mfcc, nuclei=nuclei, syllables=sylls,
                    phrases=phrases_from_syllables(sylls), spans=spans, trend=trend,
                    quality=quality, is_reference=reference)


def analyze_reference(x_raw: np.ndarray, cfg: Config) -> Analysis:
    """원어민 구간 분석 (설계 11장 analyzeReference)."""
    return analyze(x_raw, cfg, reference=True)


def set_syllable_bounds(ref: Analysis, bounds_s: list[float]) -> None:
    """사용자가 고친 음절 경계(초)를 반영한다 (설계 11장 setSyllableBounds).

    경계 b0 < b1 < ... < bn이 음절 n개를 만든다. 음절 끝에 걸친 쉼은 음절에서 뺀다.
    """
    b = sorted(int(round(t / ref.hop_s)) for t in bounds_s)
    in_pause = np.zeros(ref.n_frames, bool)
    for a, e in ref.pauses:
        in_pause[a:e] = True
    sylls = []
    for s, e in zip(b[:-1], b[1:]):
        while s < e and in_pause[s]:
            s += 1
        while e > s and in_pause[e - 1]:
            e -= 1
        if e > s:
            sylls.append((s, e))
    ref.syllables = sylls
    ref.phrases = phrases_from_syllables(sylls)
