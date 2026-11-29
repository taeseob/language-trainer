"""리샘플링, 음량 맞추기, 품질 검사 (설계 6장).

파일을 읽고 쓰는 일은 엔진이 아니라 앱(OS 디코더) 쪽 일이라 fileio.py에 따로 둔다(설계 4장, 5.1).
"""

from dataclasses import dataclass, field
from math import gcd

import numpy as np
from scipy.signal import resample_poly

from .config import Config
from .features import frame_count, intensity_db


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """다상(polyphase) FIR 리샘플링. 엔진 안에서 직접 하므로 OS 리샘플러에 기대지 않는다."""
    if sr_in == sr_out:
        return x.astype(np.float32)
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def normalize(x: np.ndarray, cfg: Config) -> np.ndarray:
    """말소리 구간 음량(상위 5% 프레임)이 -20 dBFS가 되도록 맞춘다."""
    db = intensity_db(x, cfg.intensity_win, cfg.hop, frame_count(len(x), cfg.hop))
    level = np.percentile(db, 95)
    gain = 10 ** ((-20.0 - level) / 20)
    return (x * gain).astype(np.float32)


@dataclass
class QualityReport:
    ok: bool = True
    issues: list = field(default_factory=list)  # 문제 코드
    messages: list = field(default_factory=list)  # 사용자 안내 문구
    speech_dbfs: float = 0.0
    noise_dbfs: float = 0.0
    snr_db: float = 0.0
    clip_ratio: float = 0.0
    length_ratio: float | None = None

    def add(self, code: str, message: str) -> None:
        self.ok = False
        self.issues.append(code)
        self.messages.append(message)


def check_quality(x: np.ndarray, cfg: Config, speech_frames: int | None = None,
                  ref_speech_frames: int | None = None) -> QualityReport:
    """녹음 직후 품질 검사 (설계 6.3). 정규화 전의 원래 음량으로 검사한다."""
    rep = QualityReport()
    db = intensity_db(x, cfg.intensity_win, cfg.hop, frame_count(len(x), cfg.hop))
    rep.speech_dbfs = float(np.percentile(db, 95))
    rep.noise_dbfs = float(np.percentile(db, 10))
    rep.snr_db = rep.speech_dbfs - rep.noise_dbfs
    rep.clip_ratio = float(np.mean(np.abs(x) >= cfg.clip_level)) if len(x) else 0.0

    if rep.speech_dbfs < cfg.min_speech_dbfs:
        rep.add("too_quiet", "조금 더 크게 말해 주세요.")
    if rep.clip_ratio > cfg.max_clip_ratio:
        rep.add("clipping", "소리가 찢어졌어요. 마이크에서 조금 떨어져 주세요.")
    if rep.snr_db < cfg.min_snr_db:
        rep.add("noisy", "잡음이 커요. 조용한 곳에서 녹음해 주세요.")
    if speech_frames is not None and ref_speech_frames:
        rep.length_ratio = speech_frames / ref_speech_frames
        lo, hi = cfg.length_ratio_range
        if not lo <= rep.length_ratio <= hi:
            rep.add("length", "구간 전체를 따라 말해 주세요.")
    return rep
