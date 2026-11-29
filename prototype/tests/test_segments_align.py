"""음절 찾기, 쉼 찾기, 시간 정렬 (설계 7.2, 7.4, 8장)."""

import numpy as np
import pytest

from trainer_proto import CompareOptions, analyze_reference, compare
from trainer_proto.synth import NATIVE, OTHER_SPEAKER, Scenario, render, render_learner, stress_sentence, tonal_sentence


@pytest.mark.parametrize("sentence", ["tonal", "stress"])
@pytest.mark.parametrize("speaker", ["native", "other"])
def test_syllable_count_and_pauses(cfg, sentence, speaker):
    sylls = tonal_sentence() if sentence == "tonal" else stress_sentence()
    x, truth = render(sylls, NATIVE if speaker == "native" else OTHER_SPEAKER, cfg.sr)
    ref = analyze_reference(x, cfg)
    assert len(ref.syllables) == len(truth.syllables)
    assert len(ref.pauses) == len(truth.pauses)
    for (a, b), (ta, tb) in zip(ref.pauses, truth.pauses):
        assert abs(a * ref.hop_s - ta) < 0.04 and abs(b * ref.hop_s - tb) < 0.04
    # 음절 중심은 각 참값 모음 안에 있어야 한다
    for n, (va, vb) in zip(ref.nuclei, truth.vowels):
        assert va - 0.03 <= n * ref.hop_s <= vb + 0.03


@pytest.mark.parametrize("sentence", ["tonal", "stress"])
@pytest.mark.parametrize("name", ["good", "good_other"])
def test_alignment_boundary_error(cfg, natives, sentence, name):
    """원어민 참값 음절 경계를 정렬로 옮겼을 때 사용자 참값 경계와의 평균 오차 (설계 13.1: 50 ms 이내)."""
    x, truth_ref, ref = natives[sentence]
    from trainer_proto.synth import OTHER_SPEAKER as OTHER, SAME_SPEAKER
    sc = Scenario(name, sentence, "", None, OTHER if name == "good_other" else SAME_SPEAKER)
    y, truth_usr = render_learner(sc, cfg.sr)
    res = compare(ref, y, CompareOptions(tonal=sentence == "tonal"), cfg)
    assert res.ok
    r2u = res.curves["r2u"]
    errs = []
    for (ra, rb), (ua, ub) in zip(truth_ref.syllables, truth_usr.syllables):
        for rt, ut in ((ra, ua), (rb, ub)):
            mapped = r2u[int(round(rt / ref.hop_s))] * ref.hop_s
            errs.append(abs(mapped - ut))
    assert np.mean(errs) < 0.05
    if name == "good_other":
        assert res.alignment["alpha"] >= 1.05  # 성도가 짧은 화자 -> 배율 1보다 큼
    else:
        assert abs(res.alignment["alpha"] - 1.0) <= 0.05
