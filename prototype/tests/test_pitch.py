"""피치 추출 정확도 (설계 7.1)."""

import numpy as np
import pytest

from trainer_proto.audio import normalize
from trainer_proto.features import frame_count, intensity_db
from trainer_proto.pitch import track_pitch
from trainer_proto.segments import silence_mask
from trainer_proto import synth as S


def _harmonic_sweep(f_start, f_end, dur, sr):
    t = np.arange(int(dur * sr)) / sr
    f = f_start * (f_end / f_start) ** (t / dur)
    phase = 2 * np.pi * np.cumsum(f) / sr
    x = sum(np.sin(h * phase) / h for h in range(1, 15))
    return (0.1 * x).astype(np.float32), f


@pytest.mark.parametrize("f0,f1", [(90, 180), (180, 300), (300, 150)])
def test_sweep_accuracy(cfg, f0, f1):
    x, f_true = _harmonic_sweep(f0, f1, 1.0, cfg.sr)
    n = frame_count(len(x), cfg.hop)
    f0_est, _ = track_pitch(x, cfg, n)
    centers = np.minimum(np.arange(n) * cfg.hop, len(x) - 1)
    inner = slice(5, n - 5)
    est, ref = f0_est[inner], f_true[centers][inner]
    assert np.mean(~np.isnan(est)) > 0.95
    ok = ~np.isnan(est)
    err = np.abs(12 * np.log2(est[ok] / ref[ok]))
    assert np.mean(err) < 0.3
    assert np.max(err) < 1.0


def _true_semitones(truth, sylls, n):
    pts = sorted((a + r * (b - a), s) for (a, b), sy in zip(truth.vowels, sylls) for r, s in sy.pitch)
    t = np.arange(n) * 0.01
    return np.interp(t, [p[0] for p in pts], [p[1] for p in pts])


@pytest.mark.parametrize("sentence", ["tonal", "stress"])
@pytest.mark.parametrize("speaker", ["native", "other"])
def test_sentence_voicing_and_accuracy(cfg, sentence, speaker):
    sylls = S.tonal_sentence() if sentence == "tonal" else S.stress_sentence()
    spk = S.NATIVE if speaker == "native" else S.OTHER_SPEAKER
    x, truth = S.render(sylls, spk, cfg.sr)
    x = normalize(x, cfg)
    n = frame_count(len(x), cfg.hop)
    sil = silence_mask(intensity_db(x, cfg.intensity_win, cfg.hop, n), cfg)
    f0, _ = track_pitch(x, cfg, n, sil)
    vowel = np.zeros(n, bool)
    for a, b in truth.vowels:
        vowel[int(a * 100) + 2 : int(b * 100) - 1] = True
    assert np.mean(~np.isnan(f0[vowel])) > 0.9
    true_hz = spk.f0 * 2 ** (_true_semitones(truth, sylls, n) / 12)
    v = vowel & ~np.isnan(f0)
    err = np.abs(12 * np.log2(f0[v] / true_hz[v]))
    assert np.mean(err > 2) < 0.02  # 옥타브 튐 등 큰 오류
    assert np.mean(err[err <= 2]) < 0.5
    # 무성 자음(마찰음, 파열음 기식)을 유성으로 잘못 보지 않는다
    unvoiced = np.zeros(n, bool)
    for (s0, _), (v0, _), sy in zip(truth.syllables, truth.vowels, sylls):
        if all(S.CONSONANTS[c]["kind"] in ("fric", "stop") for c in sy.onset):
            unvoiced[int(s0 * 100) + 1 : int(v0 * 100) - 2] = True
    unvoiced &= ~sil
    assert np.mean(~np.isnan(f0[unvoiced])) < 0.05
