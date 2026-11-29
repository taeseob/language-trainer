"""오디오 파일 읽기: libsndfile 형식, ffmpeg 자동 변환(m4a 등), 오류 안내."""

import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from trainer_proto import CompareOptions, analyze_reference, compare
from trainer_proto import fileio
from trainer_proto.fileio import AudioReadError, load_audio
from trainer_proto.synth import DEFAULT_TESTDATA_DIR

TD = DEFAULT_TESTDATA_DIR
HAS_FFMPEG = shutil.which("ffmpeg") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg 없음")


@pytest.fixture(autouse=True)
def _clear_cache():
    fileio._decoded.clear()
    yield
    fileio._decoded.clear()


def _to_m4a(src, dst):
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(src), "-ac", "1",
                    "-c:a", "aac", "-b:a", "64k", "-y", str(dst)], check=True)


@pytest.mark.parametrize("ext,fmt,sub,sr", [("wav", "WAV", "PCM_16", 44100), ("flac", "FLAC", "PCM_24", 48000),
                                            ("ogg", "OGG", "VORBIS", 44100), ("mp3", "MP3", "MPEG_LAYER_III", 44100)])
def test_libsndfile_formats_read_directly(cfg, tmp_path, ext, fmt, sub, sr):
    t = np.arange(sr) / sr
    stereo = np.stack([np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 330 * t)], axis=1) * 0.3
    p = tmp_path / f"a.{ext}"
    sf.write(p, stereo, sr, format=fmt, subtype=sub)
    notes = []
    x = load_audio(p, cfg, notify=notes.append)
    assert abs(len(x) / cfg.sr - 1.0) < 0.06 and x.ndim == 1
    assert notes == []  # ffmpeg를 쓰지 않았다


@needs_ffmpeg
def test_m4a_is_converted_and_compared(cfg, tmp_path):
    for name in ("native", "tone_error"):
        _to_m4a(TD / f"tonal/{name}.wav", tmp_path / f"{name}.m4a")
    notes = []
    ref_wav = load_audio(TD / "tonal/native.wav", cfg)
    ref_m4a = load_audio(tmp_path / "native.m4a", cfg, notify=notes.append)
    assert abs(len(ref_m4a) - len(ref_wav)) / cfg.sr < 0.05
    assert notes == ["알림: ffmpeg로 변환해서 읽었어요: native.m4a"]
    load_audio(tmp_path / "native.m4a", cfg, notify=notes.append)
    assert len(notes) == 1  # 같은 파일은 다시 변환하지 않는다
    res = compare(analyze_reference(ref_m4a, cfg), load_audio(tmp_path / "tone_error.m4a", cfg),
                  CompareOptions(tonal=True), cfg)
    assert res.ok and [f.syllable for f in res.flags_of("tone")] == [4]


@needs_ffmpeg
def test_ffmpeg_reads_local_files_only(cfg, tmp_path, monkeypatch):
    """ffmpeg에 로컬 파일만 열도록 제한을 거는지 확인한다 (C1: 네트워크를 쓰지 않는다)."""
    _to_m4a(TD / "tonal/native.wav", tmp_path / "a.m4a")
    seen = []
    real_run = subprocess.run

    def spy(cmd, *a, **k):
        seen.append(cmd)
        return real_run(cmd, *a, **k)

    monkeypatch.setattr(fileio.subprocess, "run", spy)
    load_audio(tmp_path / "a.m4a", cfg)
    cmd = seen[0]
    assert cmd[cmd.index("-protocol_whitelist") + 1] == "file"
    assert cmd[cmd.index("-i") + 1].startswith("file:")
    with pytest.raises(AudioReadError, match="파일을 찾을 수 없어요"):
        load_audio("http://example.com/a.m4a", cfg)


def test_missing_ffmpeg_gives_install_hint(cfg, tmp_path, monkeypatch):
    p = tmp_path / "voice.m4a"
    p.write_bytes(b"\x00\x00\x00\x20ftypM4A " + b"\x00" * 200)
    monkeypatch.setattr(fileio, "find_ffmpeg", lambda: None)
    with pytest.raises(AudioReadError, match="ffmpeg를 설치하면"):
        load_audio(p, cfg)


def test_ffmpeg_env_var_must_exist(cfg, tmp_path, monkeypatch):
    p = tmp_path / "voice.m4a"
    p.write_bytes(b"not audio")
    monkeypatch.setenv(fileio.FFMPEG_ENV, str(tmp_path / "no-ffmpeg"))
    with pytest.raises(AudioReadError, match=fileio.FFMPEG_ENV):
        load_audio(p, cfg)


@needs_ffmpeg
def test_unreadable_and_silent_files(cfg, tmp_path):
    junk = tmp_path / "junk.m4a"
    junk.write_bytes(b"not audio at all" * 10)
    with pytest.raises(AudioReadError, match="ffmpeg로도 읽지 못했어요"):
        load_audio(junk, cfg)
    video = tmp_path / "no_audio.mkv"
    r = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
                        "color=c=black:s=16x16:d=1", "-c:v", "mpeg4", "-y", str(video)])
    if r.returncode != 0:
        pytest.skip("소리 없는 영상 파일을 만들지 못함")
    with pytest.raises(AudioReadError, match="소리가 들어 있지 않은 파일"):
        load_audio(video, cfg)
