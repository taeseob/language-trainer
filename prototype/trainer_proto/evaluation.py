"""시험 행렬 판정 (설계 13.1).

합성 음성 시험과 실제 녹음 평가(manifest)가 같은 판정 규칙을 쓴다.
target은 원어민 구간에서 고친 음절 번호(0부터)다. 실제 녹음 manifest에는
`analyze` 명령의 그림에 보이는 번호(1부터)를 적는다.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from .compare import CompareOptions, CompareResult, compare
from .config import Config

SCENARIOS = {
    "good": "잘 따라 한 녹음",
    "good_other": "다른 사람(가능하면 다른 성별)이 잘 따라 한 녹음",
    "flat": "억양을 평평하게 한 녹음",
    "final_reversed": "문장 끝 방향을 반대로 한 녹음",
    "tone_error": "성조 하나를 틀린 녹음",
    "substitution": "소리 하나를 바꾼 녹음",
    "deletion": "소리(음절) 하나를 뺀 녹음",
    "insertion": "소리(음절) 하나를 더한 녹음 (target 음절 뒤)",
    "uniform_rhythm": "모든 음절을 고른 길이로 말한 녹음",
    "shortened_long": "긴 음절을 짧게 말한 녹음",
    "epenthesis": "자음 뒤에 모음을 넣어 말한 녹음",
    "stress_shift": "강조하는 음절을 바꾼 녹음 (target: 새로 강조한 음절)",
    "missing_pause": "원어민이 쉬는 곳에서 쉬지 않은 녹음 (target: 쉼 앞 음절)",
    "extra_pause": "원어민이 쉬지 않는 곳에서 쉰 녹음 (target: 쉼 앞 음절)",
    "word_breaks": "단어마다 끊어 말한 녹음",
    "slow": "천천히 말한 녹음",
    "long_pauses": "쉼만 길게 넣은 녹음",
    "different": "다른 문장을 말한 녹음",
}

NEEDS_TARGET = {"tone_error", "substitution", "deletion", "insertion", "shortened_long",
                "epenthesis", "stress_shift", "missing_pause", "extra_pause"}


def _at(res: CompareResult, kind: str, lo: int, hi: int) -> list:
    return [f for f in res.flags_of(kind) if f.syllable is not None and lo <= f.syllable <= hi]


def check(name: str, res: CompareResult, target: int | None = None) -> tuple[bool, str]:
    """(통과 여부, 설명)."""
    if name not in SCENARIOS:
        raise ValueError(f"알 수 없는 시나리오: {name}")
    if name in NEEDS_TARGET and target is None:
        raise ValueError(f"{name}에는 target(음절 번호)이 필요합니다")
    if name == "different":
        ok = (not res.ok) and res.failure == "alignment"
        return ok, "정렬 신뢰도 미달로 다시 녹음 안내" if ok else "다른 문장인데 비교 결과를 냈음"
    if not res.ok:
        return False, f"비교 실패({res.failure}): {' '.join(res.messages)}"
    problems = [f for f in res.flags if f.kind != "speed"]
    t = target

    if name in ("good", "good_other"):
        tones = res.flags_of("tone")
        ok = len(problems) <= 2 and not tones
        return ok, f"표시 {len(problems)}곳, 성조 오류 {len(tones)}곳"
    if name == "flat":
        f = [x for x in res.flags_of("intonation_range") if x.detail.get("ratio", 1) < 1]
        return bool(f), f"높낮이 폭 비율 {res.intonation.get('range_ratio'):.2f}"
    if name == "final_reversed":
        return bool(res.flags_of("final_direction")), str(res.intonation.get("final"))
    if name == "tone_error":
        hit = _at(res, "tone", t, t)
        others = [f for f in res.flags_of("tone") if f.syllable != t]
        return bool(hit) and not others, f"목표 음절 표시 {bool(hit)}, 다른 음절 성조 오류 {len(others)}곳"
    if name == "substitution":
        hit = _at(res, "diff", t, t)
        others = [f for f in res.flags_of("diff") if f.syllable != t]
        return bool(hit) and len(others) <= 1, f"목표 음절 표시 {bool(hit)}, 다른 음절 {len(others)}곳"
    if name == "deletion":
        return bool(_at(res, "missing_sound", t - 1, t + 1)), "빠진 소리 표시 위치 확인"
    if name == "insertion":
        return bool(_at(res, "extra_sound", t, t + 1)), "더해진 소리 표시 위치 확인"
    if name == "uniform_rhythm":
        f = [x for x in res.flags_of("rhythm_contrast") if x.detail.get("ratio", 1) < 1]
        return bool(f), f"nPVI 비율 {res.rhythm.get('npvi_ratio'):.2f}"
    if name == "shortened_long":
        f = [x for x in _at(res, "length", t, t) if x.detail.get("ratio", 1) < 1]
        return bool(f), "짧은 음절 표시 확인"
    if name == "epenthesis":
        return bool(_at(res, "epenthesis", t, t)), "모음 삽입 표시 확인"
    if name == "stress_shift":
        f = [x for x in res.flags_of("stress_position")
             if t in (x.detail.get("ref_top"), x.detail.get("user_top"))]
        return bool(f), "강조 위치 경고 확인"
    if name == "missing_pause":
        return bool(_at(res, "missing_pause", t - 1, t + 1)), "빠진 쉼 표시 확인"
    if name == "extra_pause":
        return bool(_at(res, "extra_pause", t - 1, t + 1)), "더해진 쉼 표시 확인"
    if name == "word_breaks":
        n = len(res.flags_of("linking"))
        return n >= 2, f"이어 말하기 표시 {n}곳"
    o, a = res.rhythm["speed_overall"], res.rhythm["speed_articulation"]
    if name == "slow":
        return o < 0.8 and a < 0.85, f"전체 속도 {o:.2f}, 조음 속도 {a:.2f}"
    if name == "long_pauses":
        return o < 0.85 and a >= 0.9, f"전체 속도 {o:.2f}, 조음 속도 {a:.2f}"
    raise AssertionError(name)


@dataclass
class CaseResult:
    name: str
    scenario: str
    passed: bool
    detail: str


class ManifestError(ValueError):
    """manifest.json 형식 오류."""


def load_manifest(path) -> tuple[Path, list[dict]]:
    """manifest를 읽고 미리 검사한다. 평가를 시작하기 전에 형식 오류를 모두 알려 준다."""
    path = Path(path)
    if not path.exists():
        raise ManifestError(f"manifest 파일을 찾을 수 없어요: {path}")
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ManifestError(f"manifest가 올바른 JSON이 아니에요: {path} ({e})") from None
    cases = spec.get("cases") if isinstance(spec, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ManifestError('manifest에는 {"cases": [...]} 목록이 있어야 해요')
    base = path.parent
    problems = []
    for i, case in enumerate(cases, 1):
        label = f"{i}번째 항목({case.get('name', '이름 없음')})" if isinstance(case, dict) else f"{i}번째 항목"
        if not isinstance(case, dict):
            problems.append(f"{label}: 객체여야 해요")
            continue
        for key in ("native", "learner", "scenario"):
            if key not in case:
                problems.append(f"{label}: '{key}'가 없어요")
        sc = case.get("scenario")
        if sc is not None and sc not in SCENARIOS:
            problems.append(f"{label}: 알 수 없는 scenario '{sc}' (가능: {', '.join(SCENARIOS)})")
        if sc in NEEDS_TARGET and case.get("target_syllable") is None:
            problems.append(f"{label}: scenario '{sc}'에는 target_syllable(1부터)이 필요해요")
        tgt = case.get("target_syllable")
        if tgt is not None and (not isinstance(tgt, int) or tgt < 1):
            problems.append(f"{label}: target_syllable은 1 이상의 정수여야 해요")
        for key in ("native", "learner"):
            if key in case and not (base / case[key]).exists():
                problems.append(f"{label}: 파일이 없어요: {base / case[key]}")
    if problems:
        raise ManifestError("manifest에 문제가 있어요:\n  " + "\n  ".join(problems))
    return base, cases


def evaluate_manifest(path, cfg: Config, out_dir=None, plot: bool = True, on_result=None,
                      notify=None) -> list[CaseResult]:
    """실제 녹음 평가. manifest 형식은 docs/runbook.md 참고.

    on_result(CaseResult)를 주면 항목이 끝날 때마다 부른다 (진행 상황 출력용).
    notify(문구)는 m4a 같은 파일을 ffmpeg로 바꿔 읽었을 때 부른다.
    """
    from .analysis import analyze_reference, set_syllable_bounds
    from .fileio import load_audio

    base, cases = load_manifest(path)
    refs = {}
    out = []
    for case in cases:
        bounds = case.get("syllable_bounds")
        key = (case["native"], case.get("ref_start"), case.get("ref_end"), tuple(bounds or ()))
        if key not in refs:
            x = load_audio(base / case["native"], cfg, case.get("ref_start"), case.get("ref_end"), notify)
            refs[key] = analyze_reference(x, cfg)
            if bounds:
                set_syllable_bounds(refs[key], bounds)
        y = load_audio(base / case["learner"], cfg, notify=notify)
        res = compare(refs[key], y, CompareOptions(tonal=bool(case.get("tonal", False))), cfg)
        tgt = case.get("target_syllable")
        tgt = None if tgt is None else int(tgt) - 1
        passed, detail = check(case["scenario"], res, tgt)
        name = case.get("name", Path(case["learner"]).stem)
        r = CaseResult(name, case["scenario"], passed, detail)
        out.append(r)
        if out_dir is not None:
            from .report import save_outputs
            save_outputs(res, Path(out_dir), name, plot=plot)
        if on_result:
            on_result(r)
    return out
