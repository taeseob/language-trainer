"""저장소의 시험용 합성 음성(testdata/synthetic)을 확인한다.

- 파일이 합성기 코드와 어긋나지 않았는지 (다시 만들어 표본 단위로 비교)
- 저장된 파일로 시험 행렬을 돌리면 모두 통과하는지 (실제 녹음 평가와 같은 경로)
"""

import json

import numpy as np
import pytest
import soundfile as sf

from trainer_proto.evaluation import evaluate_manifest
from trainer_proto.synth import DEFAULT_TESTDATA_DIR, export_testdata

DATA = DEFAULT_TESTDATA_DIR
pytestmark = pytest.mark.skipif(not (DATA / "manifest.json").exists(), reason="testdata/synthetic 없음")


def test_files_match_generator(tmp_path):
    export_testdata(tmp_path)
    saved = sorted(p.relative_to(DATA) for p in DATA.rglob("*.wav"))
    fresh = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*.wav"))
    assert saved == fresh, "파일 목록이 다릅니다. python -m trainer_proto make-testdata로 다시 만드세요"
    for rel in saved:
        a, sr_a = sf.read(DATA / rel, dtype="int16")
        b, sr_b = sf.read(tmp_path / rel, dtype="int16")
        assert sr_a == sr_b == 16000
        assert len(a) == len(b), rel
        assert np.max(np.abs(a.astype(int) - b.astype(int))) <= 2, f"{rel}가 합성기와 다릅니다"
    for name in ("manifest.json", "truth.json"):
        assert json.loads((DATA / name).read_text("utf-8")) == json.loads((tmp_path / name).read_text("utf-8"))


def test_manifest_and_truth_are_consistent():
    manifest = json.loads((DATA / "manifest.json").read_text("utf-8"))
    truth = json.loads((DATA / "truth.json").read_text("utf-8"))["files"]
    for case in manifest["cases"]:
        for key in ("native", "learner"):
            assert (DATA / case[key]).exists()
            assert case[key] in truth
        t = truth[case["learner"]]
        assert t["scenario"] == case["scenario"]
        assert t.get("target_syllable") == case.get("target_syllable")
        assert len(t["syllables"]) == len(t["syllable_labels"]) == len(t["vowels"])


def test_saved_files_pass_test_matrix(cfg):
    results = evaluate_manifest(DATA / "manifest.json", cfg)
    failed = [(r.name, r.detail) for r in results if not r.passed]
    assert len(results) == 30 and not failed, failed
