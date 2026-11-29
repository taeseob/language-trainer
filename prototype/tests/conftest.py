import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trainer_proto import DEFAULT, analyze_reference  # noqa: E402
from trainer_proto.synth import render_native  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return DEFAULT


@pytest.fixture(scope="session")
def natives(cfg):
    """합성 원어민 구간: {문장: (신호, 참값, 분석 결과)}"""
    out = {}
    for sentence in ("tonal", "stress"):
        x, truth = render_native(sentence, cfg.sr)
        out[sentence] = (x, truth, analyze_reference(x, cfg))
    return out
