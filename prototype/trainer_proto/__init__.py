"""Language Trainer 0단계 시제품: 원어민 음성과 사용자 음성을 소리만으로 비교한다.

설계 문서: docs/design.md
"""

from .analysis import Analysis, analyze_reference, set_syllable_bounds
from .compare import CompareOptions, CompareResult, Flag, compare
from .config import DEFAULT, Config

__all__ = ["Analysis", "analyze_reference", "set_syllable_bounds", "CompareOptions",
           "CompareResult", "Flag", "compare", "Config", "DEFAULT"]
