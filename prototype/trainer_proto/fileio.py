"""오디오 파일 읽기와 쓰기 (개발 도구용, 엔진에는 들어가지 않는다).

앱에서는 OS 디코더가 파일을 읽어 PCM을 엔진에 넘긴다(설계 4장, 5.1). 시제품에서는 이 모듈이 그 역할을 한다.

- libsndfile(soundfile)이 읽는 형식은 그대로 읽는다: wav, flac, ogg, opus, mp3, aiff, caf 등
- 그 밖의 형식(m4a, aac, webm, mp4, mov 등)은 ffmpeg가 있으면 임시 wav(32비트 실수, 원래 표본 주파수)로
  바꿔서 읽는다. 16 kHz로 바꾸는 일은 다른 형식과 똑같이 엔진의 리샘플러가 한다.
- ffmpeg는 PATH에서 찾는다. 환경 변수 TRAINER_PROTO_FFMPEG에 ffmpeg 실행 파일 경로를 줄 수도 있다.
- ffmpeg에는 로컬 파일만 열도록 제한을 건다(-protocol_whitelist file). 네트워크를 쓰지 않는다(C1).
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import resample
from .config import Config

FFMPEG_ENV = "TRAINER_PROTO_FFMPEG"
FFMPEG_TIMEOUT_S = 300
_CACHE_MAX = 8
_decoded: dict = {}  # ffmpeg로 바꾼 결과: (경로, 수정 시각, 크기) -> (표본, 표본 주파수)

INSTALL_HINT = ("ffmpeg를 설치하면 자동으로 변환해 읽어요 (macOS: brew install ffmpeg, "
                "Ubuntu: sudo apt install ffmpeg, Windows: ffmpeg.org에서 내려받아 PATH에 추가). "
                f"PATH에 없으면 환경 변수 {FFMPEG_ENV}에 ffmpeg 경로를 지정하세요.")


class AudioReadError(Exception):
    """오디오 파일을 읽지 못함. 메시지는 사용자에게 그대로 보여 준다."""


def find_ffmpeg() -> str | None:
    custom = os.environ.get(FFMPEG_ENV)
    if custom:
        if not Path(custom).is_file():
            raise AudioReadError(f"{FFMPEG_ENV}에 지정한 ffmpeg가 없어요: {custom}")
        return custom
    return shutil.which("ffmpeg")


def _decode_with_ffmpeg(path: Path, ffmpeg: str) -> tuple[np.ndarray, int]:
    with tempfile.TemporaryDirectory(prefix="trainer_proto_") as d:
        out = Path(d) / "decoded.wav"
        cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
               "-protocol_whitelist", "file", "-i", f"file:{path}",
               "-map", "0:a:0", "-vn", "-c:a", "pcm_f32le", "-y", str(out)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=FFMPEG_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise AudioReadError(f"ffmpeg 변환이 {FFMPEG_TIMEOUT_S}초 안에 끝나지 않았어요: {path}") from None
        except OSError as e:
            raise AudioReadError(f"ffmpeg를 실행하지 못했어요: {ffmpeg} ({e})") from None
        if r.returncode != 0 or not out.exists():
            err = r.stderr.strip()
            if "matches no streams" in err:
                raise AudioReadError(f"소리가 들어 있지 않은 파일이에요: {path}")
            last = err.splitlines()[-1] if err else "알 수 없는 오류"
            raise AudioReadError(f"ffmpeg로도 읽지 못했어요: {path}\n  ({last})")
        data, sr = sf.read(str(out), dtype="float32", always_2d=True)
    return data, int(sr)


def read_file(path, notify=None) -> tuple[np.ndarray, int]:
    """파일의 (표본[프레임, 채널], 표본 주파수). notify(문구)는 ffmpeg로 바꿔 읽었을 때 한 번 부른다."""
    p = Path(path)
    if not p.is_file():
        raise AudioReadError(f"파일을 찾을 수 없어요: {p}")
    try:
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        return data, int(sr)
    except (RuntimeError, ValueError, TypeError) as e:
        sf_error = e
    st = p.stat()
    key = (str(p.resolve()), st.st_mtime_ns, st.st_size)
    if key in _decoded:
        return _decoded[key]
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise AudioReadError(f"이 형식은 바로 읽을 수 없어요: {p}\n  ({sf_error})\n  {INSTALL_HINT}")
    data, sr = _decode_with_ffmpeg(p, ffmpeg)
    if len(_decoded) >= _CACHE_MAX:
        _decoded.pop(next(iter(_decoded)))
    _decoded[key] = (data, sr)
    if notify:
        notify(f"알림: ffmpeg로 변환해서 읽었어요: {p.name}")
    return data, sr


def load_audio(path, cfg: Config, start: float | None = None, end: float | None = None,
               notify=None) -> np.ndarray:
    """파일을 모노, cfg.sr로 불러온다. start/end(초)를 주면 그 구간만 자른다."""
    data, file_sr = read_file(path, notify)
    if len(data) == 0:
        raise AudioReadError(f"소리가 들어 있지 않은 파일이에요: {path}")
    x = data.mean(axis=1)
    if start is not None or end is not None:
        a = 0 if start is None else int(round(start * file_sr))
        b = len(x) if end is None else int(round(end * file_sr))
        x = x[max(a, 0) : min(b, len(x))]
    return resample(x, file_sr, cfg.sr)


def write_audio(path, x: np.ndarray, sr: int) -> None:
    peak = np.max(np.abs(x)) if len(x) else 0.0
    y = x / peak * 0.9 if peak > 0.95 else x
    sf.write(str(path), y, sr, subtype="PCM_16")
