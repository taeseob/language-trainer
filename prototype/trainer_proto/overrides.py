"""명령줄에서 파라미터를 바꾸는 도구 (`--set 이름=값`, `--config 파일.json`).

0단계에서 실제 녹음으로 기준값을 조정할 때 쓴다. 개발용이며 엔진에는 들어가지 않는다.
"""

import json
from dataclasses import fields, replace
from pathlib import Path

from .config import Config

FIXED = {"sr", "hop"}  # 설계상 고정 (6.1, 12장)


class ConfigError(ValueError):
    """잘못된 파라미터 이름이나 값."""


def config_as_dict(cfg: Config) -> dict:
    out = {}
    for f in fields(cfg):
        v = getattr(cfg, f.name)
        out[f.name] = list(v) if isinstance(v, tuple) else v
    return out


def _coerce(name: str, value, default):
    """문자열이나 JSON 값을 기본값과 같은 타입으로 바꾼다."""
    try:
        if isinstance(default, tuple):
            if isinstance(value, str):
                text = value.strip()
                value = json.loads(text) if text.startswith("[") else [v for v in text.split(",") if v.strip()]
            if not isinstance(value, (list, tuple)) or len(value) != len(default):
                raise ValueError(f"값 {len(default)}개가 필요해요 (예: {','.join(str(v) for v in default)})")
            return tuple(type(d)(v) for d, v in zip(default, value))
        if isinstance(default, bool):
            if isinstance(value, str):
                if value.lower() not in ("true", "false", "1", "0"):
                    raise ValueError("true 또는 false여야 해요")
                return value.lower() in ("true", "1")
            return bool(value)
        if isinstance(default, int):
            f = float(value)
            if f != int(f):
                raise ValueError("정수여야 해요")
            return int(f)
        return type(default)(value)
    except (TypeError, ValueError, json.JSONDecodeError) as e:
        raise ConfigError(f"{name}의 값이 잘못됐어요: {value!r} ({e})") from None


def apply_overrides(cfg: Config, pairs=(), file=None) -> Config:
    """`이름=값` 목록과 JSON 파일로 파라미터를 바꾼 새 Config를 만든다. 파일을 먼저, 목록을 나중에 적용한다."""
    known = {f.name: getattr(cfg, f.name) for f in fields(cfg)}
    raw = []
    if file:
        p = Path(file)
        if not p.exists():
            raise ConfigError(f"설정 파일을 찾을 수 없어요: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ConfigError(f"설정 파일이 올바른 JSON이 아니에요: {p} ({e})") from None
        if not isinstance(data, dict):
            raise ConfigError(f'설정 파일은 {{"이름": 값}} 형식이어야 해요: {p}')
        raw += list(data.items())
    for pair in pairs or ():
        if "=" not in pair:
            raise ConfigError(f"'{pair}': 이름=값 형식이어야 해요 (예: diff_z_min=2.0)")
        k, v = pair.split("=", 1)
        raw.append((k.strip(), v.strip()))
    updates = {}
    for k, v in raw:
        if k not in known:
            raise ConfigError(f"알 수 없는 파라미터: {k} (목록: trainer-proto config)")
        if k in FIXED:
            raise ConfigError(f"{k}는 설계상 고정이라 바꿀 수 없어요")
        updates[k] = _coerce(k, v, known[k])
    return replace(cfg, **updates)
