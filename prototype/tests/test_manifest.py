"""실제 녹음 평가 경로: 파일 불러오기(44.1 kHz -> 16 kHz), manifest, 판정."""

import json

import soundfile as sf

from trainer_proto.audio import resample
from trainer_proto.evaluation import evaluate_manifest
from trainer_proto.synth import Scenario, render_learner, render_native, SAME_SPEAKER


def test_evaluate_manifest_roundtrip(cfg, tmp_path):
    x, _ = render_native("tonal", cfg.sr)
    sf.write(tmp_path / "native.wav", resample(x, cfg.sr, 44100), 44100)
    cases = []
    for name, target in (("good", None), ("tone_error", 4)):
        y, _ = render_learner(Scenario(name, "tonal", "", target, SAME_SPEAKER), cfg.sr)
        sf.write(tmp_path / f"{name}.wav", resample(y, cfg.sr, 44100), 44100)
        case = {"name": name, "native": "native.wav", "learner": f"{name}.wav", "tonal": True,
                "scenario": name}
        if target is not None:
            case["target_syllable"] = target + 1
        cases.append(case)
    (tmp_path / "manifest.json").write_text(json.dumps({"cases": cases}), encoding="utf-8")
    results = evaluate_manifest(tmp_path / "manifest.json", cfg, tmp_path / "out")
    assert all(r.passed for r in results), [(r.name, r.detail) for r in results]
    assert (tmp_path / "out" / "tone_error.png").exists()
