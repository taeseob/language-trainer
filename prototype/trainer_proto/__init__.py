"""Language Trainer 0단계 시제품: 원어민 음성과 사용자 음성을 소리만으로 비교한다.

설계 문서: docs/design.md
"""

__version__ = "0.1.0"

from .analysis import Analysis, analyze_reference, set_syllable_bounds  # noqa: E402
from .compare import CompareOptions, CompareResult, Flag, compare  # noqa: E402
from .config import DEFAULT, Config  # noqa: E402

__all__ = ["Analysis", "analyze_reference", "set_syllable_bounds", "CompareOptions",
           "CompareResult", "Flag", "compare", "Config", "DEFAULT", "__version__"]
