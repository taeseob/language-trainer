"""설계 13.1 시험 행렬을 합성 음성으로 돌린다."""

import pytest

from trainer_proto import CompareOptions, compare
from trainer_proto.evaluation import check
from trainer_proto.synth import render_learner, scenarios

CASES = scenarios()


@pytest.mark.parametrize("sc", CASES, ids=[f"{s.sentence}-{s.name}" for s in CASES])
def test_scenario(cfg, natives, sc):
    _, _, ref = natives[sc.sentence]
    y, _ = render_learner(sc, cfg.sr)
    res = compare(ref, y, CompareOptions(tonal=sc.sentence == "tonal"), cfg)
    ok, detail = check(sc.name, res, sc.target)
    assert ok, f"{sc.description}: {detail} / 표시: {[(f.kind, f.syllable) for f in res.flags]}"


def test_quality_too_quiet(cfg, natives):
    _, _, ref = natives["stress"]
    y, _ = render_learner(CASES[0], cfg.sr)
    res = compare(ref, y * 0.002, CompareOptions(), cfg)
    assert not res.ok and res.failure == "quality" and "too_quiet" in res.quality["issues"]


def test_quality_clipping(cfg, natives):
    _, _, ref = natives["stress"]
    y, _ = render_learner(CASES[0], cfg.sr)
    res = compare(ref, (y * 40).clip(-1, 1), CompareOptions(), cfg)
    assert not res.ok and "clipping" in res.quality["issues"]
