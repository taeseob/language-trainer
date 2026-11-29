"""필수 제약을 구조로 확인한다 (설계 2.1).

C1: 분석 엔진에는 네트워크 코드가 없다.
C2: 비교 입력은 오디오와 표시 설정뿐이다. 텍스트나 언어 코드를 받는 입력이 없다.
"""

import ast
import dataclasses
import inspect
from pathlib import Path

from trainer_proto import CompareOptions, analyze_reference, compare

PKG = Path(__file__).resolve().parents[1] / "trainer_proto"
NETWORK_MODULES = {"socket", "ssl", "urllib", "http", "requests", "httpx", "aiohttp", "ftplib",
                   "smtplib", "websocket", "websockets", "grpc"}
# 합성기와 명령줄 도구는 개발용이라 엔진 검사 대상에서 뺀다
DEV_ONLY = {"synth.py", "__main__.py", "cli.py", "overrides.py", "fileio.py", "evaluation.py", "plot.py",
            "report.py"}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_c1_no_network_imports_anywhere():
    for path in PKG.glob("*.py"):
        assert not (_imports(path) & NETWORK_MODULES), f"{path.name}에 네트워크 모듈이 있습니다"


def test_c1_engine_has_no_model_files():
    model_ext = {".onnx", ".tflite", ".pt", ".pth", ".bin", ".h5", ".pb", ".safetensors"}
    assert not [p for p in PKG.rglob("*") if p.suffix in model_ext]


def test_c2_compare_inputs_are_audio_and_display_options_only():
    params = list(inspect.signature(compare).parameters)
    assert params == ["ref", "user_audio", "options", "cfg"]
    assert [f.name for f in dataclasses.fields(CompareOptions)] == ["tonal"]
    assert list(inspect.signature(analyze_reference).parameters) == ["x_raw", "cfg"]


def test_engine_modules_use_only_numeric_libraries():
    allowed = {"numpy", "scipy", "soundfile", "dataclasses", "math", "__future__"}
    for path in PKG.glob("*.py"):
        if path.name in DEV_ONLY or path.name == "__init__.py":
            continue
        extra = _imports(path) - allowed
        assert not extra, f"{path.name}: {extra}"
