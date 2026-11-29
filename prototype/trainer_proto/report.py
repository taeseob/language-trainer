"""결과를 글, JSON, 그림으로 내보낸다."""

import json
from pathlib import Path

from .compare import KINDS, CompareResult


def summary_text(res: CompareResult) -> str:
    if not res.ok:
        return "비교하지 않았어요: " + " ".join(res.messages)
    it, rh = res.intonation, res.rhythm
    lines = [
        f"정렬: VTLN 배율 {res.alignment['alpha']:.3f}, 정렬 비용 비 {res.alignment['cost_ratio']:.2f}",
        f"억양: 높낮이 폭 {it['range_ratio']:.0%}, 흐름 상관 {it['shape_corr']:.2f}",
        f"리듬: nPVI 원어민 {rh['npvi_ref']:.0f} / 사용자 {rh['npvi_user']:.0f}",
        f"음절 {len(res.syllables)}개",
        "",
    ]
    for f in res.flags:
        lines.append(f"[{KINDS[f.kind]}] {f.message}")
    if not [f for f in res.flags if f.kind != "speed"]:
        lines.append("표시할 차이가 없어요.")
    return "\n".join(lines)


def save_outputs(res: CompareResult, out_dir: Path, name: str, title: str | None = None,
                 plot: bool = True) -> dict:
    out_dir = Path(out_dir)
    js = out_dir / f"{name}.json"
    js.parent.mkdir(parents=True, exist_ok=True)  # 이름에 "tonal/good"처럼 폴더가 들어갈 수 있다
    js.write_text(json.dumps(res.to_json(), ensure_ascii=False, indent=2), encoding="utf-8")
    paths = {"json": js}
    if plot:
        from .plot import plot_result

        png = out_dir / f"{name}.png"
        plot_result(res, png, title or name)
        paths["png"] = png
    return paths
