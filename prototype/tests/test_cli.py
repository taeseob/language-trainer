"""명령줄 도구 `trainer-proto` (cli.main)와 파라미터 바꾸기."""

import json
import shutil
import subprocess

import pytest

from trainer_proto import DEFAULT
from trainer_proto.cli import EXIT_NOT_COMPARED, EXIT_OK, EXIT_USAGE, main
from trainer_proto.overrides import ConfigError, apply_overrides
from trainer_proto.synth import DEFAULT_TESTDATA_DIR

TD = DEFAULT_TESTDATA_DIR
needs_testdata = pytest.mark.skipif(not (TD / "manifest.json").exists(), reason="testdata/synthetic 없음")


def run(capsys, *argv):
    code = main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def test_version_and_help(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert "trainer-proto" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        main(["compare", "--help"])
    assert e.value.code == 0
    assert "사용법: trainer-proto compare" in capsys.readouterr().out


def test_usage_errors_exit_2(capsys):
    with pytest.raises(SystemExit) as e:
        main(["compare"])
    assert e.value.code == EXIT_USAGE
    assert "다음 인자가 필요해요" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        main(["no-such-command"])
    assert e.value.code == EXIT_USAGE


def test_config_json_and_overrides(capsys, tmp_path):
    code, out, _ = run(capsys, "config", "--json")
    assert code == EXIT_OK
    d = json.loads(out)
    assert d["vtln_range"] == [0.8, 1.2] and d["max_cost_ratio"] == 0.65
    cfg_file = tmp_path / "c.json"
    cfg_file.write_text(json.dumps({"diff_z_min": 2.0, "vtln_range": [0.8, 1.25]}), encoding="utf-8")
    code, out, _ = run(capsys, "config", "--config", cfg_file, "--set", "diff_z_min=1.5", "--set", "pause_min_frames=25")
    assert code == EXIT_OK
    assert "diff_z_min                 = 1.5  (바뀜" in out
    assert "vtln_range                 = [0.8, 1.25]  (바뀜" in out


def test_apply_overrides_types():
    cfg = apply_overrides(DEFAULT, ["vtln_range=0.75,1.25", "pause_min_frames=25", "diff_z_min=2"])
    assert cfg.vtln_range == (0.75, 1.25) and cfg.pause_min_frames == 25 and cfg.diff_z_min == 2.0
    assert isinstance(cfg.pause_min_frames, int)
    for bad in (["nope=1"], ["sr=8000"], ["diff_z_min=abc"], ["pause_min_frames=2.5"], ["vtln_range=1"], ["x"]):
        with pytest.raises(ConfigError):
            apply_overrides(DEFAULT, bad)


@needs_testdata
def test_analyze_json_and_bounds(capsys):
    code, out, _ = run(capsys, "analyze", TD / "stress/native.wav", "--no-plot", "--json")
    assert code == EXIT_OK
    d = json.loads(out)
    assert len(d["syllables"]) == 8 and len(d["pauses"]) == 1
    # analyze가 보여 준 경계에서 첫 경계 하나를 빼면 첫 두 음절이 합쳐진다
    bounds = d["bounds"].split(",")
    merged = ",".join([bounds[0]] + bounds[2:])
    code, out, _ = run(capsys, "analyze", TD / "stress/native.wav", "--no-plot", "--json", "--bounds", merged)
    assert code == EXIT_OK and len(json.loads(out)["syllables"]) == 7


@needs_testdata
def test_compare_exit_codes_and_json(capsys, tmp_path):
    code, out, _ = run(capsys, "compare", TD / "tonal/native.wav", TD / "tonal/tone_error.wav", "--tonal",
                       "--no-plot", "--out", tmp_path, "--json")
    assert code == EXIT_OK
    d = json.loads(out)
    r = d["results"][0]
    assert r["ok"] and any(f["kind"] == "tone" and f["syllable"] == 4 for f in r["flags"])
    assert (tmp_path / "tone_error.json").exists()
    code, out, _ = run(capsys, "compare", TD / "stress/native.wav", TD / "stress/good.wav",
                       TD / "stress/different.wav", "--no-save")
    assert code == EXIT_NOT_COMPARED
    assert "요약" in out and "비교 안 함" in out


@needs_testdata
def test_compare_input_errors(capsys, tmp_path):
    code, _, err = run(capsys, "compare", tmp_path / "nope.wav", TD / "stress/good.wav")
    assert code == EXIT_USAGE and "파일을 찾을 수 없어요" in err
    code, _, err = run(capsys, "compare", TD / "stress/native.wav", TD / "stress/good.wav", "--set", "nope=1")
    assert code == EXIT_USAGE and "알 수 없는 파라미터" in err
    code, _, err = run(capsys, "compare", TD / "stress/native.wav", TD / "stress/good.wav",
                       "--ref-start", "2", "--ref-end", "1")
    assert code == EXIT_USAGE and "--ref-end" in err and "알림" not in err
    fake = tmp_path / "fake.m4a"
    fake.write_text("not audio")
    code, _, err = run(capsys, "analyze", fake)
    assert code == EXIT_USAGE and "ffmpeg" in err


@needs_testdata
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg 없음")
def test_analyze_m4a_via_ffmpeg(capsys, tmp_path):
    m4a = tmp_path / "native.m4a"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(TD / "stress/native.wav"),
                    "-c:a", "aac", "-y", str(m4a)], check=True)
    code, out, err = run(capsys, "analyze", m4a, "--no-plot", "--json")
    assert code == EXIT_OK and len(json.loads(out)["syllables"]) == 8
    assert "ffmpeg로 변환해서 읽었어요: native.m4a" in err


@needs_testdata
def test_evaluate_exit_codes(capsys, tmp_path):
    code, out, _ = run(capsys, "evaluate", TD / "manifest.json", "--no-plot", "--no-save", "--json")
    assert code == EXIT_OK and json.loads(out)["passed"] == 30
    # 기준값을 지나치게 엄하게 바꾸면 시험이 실패하고 종료 코드 1
    code, out, _ = run(capsys, "evaluate", TD / "manifest.json", "--no-plot", "--no-save",
                       "--set", "max_cost_ratio=0.35")
    assert code == 1 and "실패" in out
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"cases": [{"native": "x.wav", "learner": "y.wav", "scenario": "oops"}]}))
    code, _, err = run(capsys, "evaluate", bad)
    assert code == EXIT_USAGE and "알 수 없는 scenario" in err and "파일이 없어요" in err
