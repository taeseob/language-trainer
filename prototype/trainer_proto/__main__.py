"""명령줄 도구.

  python -m trainer_proto analyze  원어민.wav [--ref-start 초 --ref-end 초] [--out 폴더]
  python -m trainer_proto compare  원어민.wav 사용자.wav [--tonal] [--ref-start 초 --ref-end 초] [--out 폴더]
  python -m trainer_proto evaluate manifest.json [--out 폴더]
  python -m trainer_proto synth    [--out 폴더]
  python -m trainer_proto make-testdata [--out 폴더]
  python -m trainer_proto praat-check 녹음.wav
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from .analysis import analyze_reference
from .audio import load_audio, write_audio
from .compare import CompareOptions, compare
from .config import DEFAULT
from .features import frame_count, intensity_db
from .segments import silence_mask


def _snap_hint(path, cfg, start, end):
    """구간 경계가 말소리 중간이면 가까운 무음 지점을 제안한다 (설계 5.1)."""
    x = load_audio(path, cfg)
    n = frame_count(len(x), cfg.hop)
    sil = silence_mask(intensity_db(x, cfg.intensity_win, cfg.hop, n), cfg)
    hints = []
    for label, t in (("시작", start), ("끝", end)):
        if t is None:
            continue
        k = int(round(t / (cfg.hop / cfg.sr)))
        if 0 <= k < n and not sil[k]:
            idx = np.flatnonzero(sil)
            if len(idx):
                near = idx[np.argmin(np.abs(idx - k))] * cfg.hop / cfg.sr
                if abs(near - t) <= 0.5:
                    hints.append(f"구간 {label}({t:.2f}초)이 말소리 중간이에요. {near:.2f}초(무음)로 옮기면 정렬이 안정돼요.")
    return hints


def cmd_analyze(a):
    cfg = DEFAULT
    for h in _snap_hint(a.native, cfg, a.ref_start, a.ref_end):
        print(h)
    ref = analyze_reference(load_audio(a.native, cfg, a.ref_start, a.ref_end), cfg)
    from .plot import plot_reference

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"{Path(a.native).stem}_reference.png"
    plot_reference(ref, png, f"원어민 구간 분석: {Path(a.native).name}")
    t = ref.hop_s
    print(f"음절 {len(ref.syllables)}개:")
    for k, (s, e) in enumerate(ref.syllables):
        print(f"  {k + 1:2d}번째 음절  {s * t:6.2f}–{e * t:6.2f}초")
    for s, e in ref.pauses:
        print(f"  쉼  {s * t:6.2f}–{e * t:6.2f}초")
    if not ref.quality.ok:
        print("알림:", " ".join(ref.quality.messages))
    print(f"그림: {png}")


def cmd_compare(a):
    cfg = DEFAULT
    for h in _snap_hint(a.native, cfg, a.ref_start, a.ref_end):
        print(h)
    ref = analyze_reference(load_audio(a.native, cfg, a.ref_start, a.ref_end), cfg)
    if not ref.quality.ok:
        print("원어민 음원 알림:", " ".join(ref.quality.messages), "비교가 부정확할 수 있어요.")
    res = compare(ref, load_audio(a.learner, cfg), CompareOptions(tonal=a.tonal), cfg)
    from .report import save_outputs, summary_text

    print(summary_text(res))
    name = a.name or Path(a.learner).stem
    paths = save_outputs(res, Path(a.out), name, f"{Path(a.native).name} ↔ {Path(a.learner).name}")
    print(f"\n결과: {paths['json']}\n그림: {paths['png']}")


def _print_table(rows):
    w = max(len(r[0]) for r in rows) + 2
    passed = sum(1 for r in rows if r[1])
    for name, ok, detail in rows:
        print(f"  {'통과' if ok else '실패'}  {name:<{w}} {detail}")
    print(f"\n통과 {passed} / {len(rows)}")
    return passed == len(rows)


def cmd_evaluate(a):
    from .evaluation import evaluate_manifest

    rows = [(f"{r.name} ({r.scenario})", r.passed, r.detail)
            for r in evaluate_manifest(a.manifest, DEFAULT, a.out)]
    sys.exit(0 if _print_table(rows) else 1)


def cmd_synth(a):
    from .evaluation import check
    from .report import save_outputs
    from .synth import render_learner, render_native, scenarios

    cfg = DEFAULT
    out = Path(a.out)
    refs = {}
    rows = []
    for sc in scenarios():
        d = out / sc.sentence
        d.mkdir(parents=True, exist_ok=True)
        if sc.sentence not in refs:
            x, _ = render_native(sc.sentence, cfg.sr)
            write_audio(d / "native.wav", x, cfg.sr)
            refs[sc.sentence] = analyze_reference(x, cfg)
            from .plot import plot_reference

            plot_reference(refs[sc.sentence], d / "native_reference.png", f"합성 원어민 ({sc.sentence})")
        y, _ = render_learner(sc, cfg.sr)
        write_audio(d / f"{sc.name}.wav", y, cfg.sr)
        res = compare(refs[sc.sentence], y, CompareOptions(tonal=sc.sentence == "tonal"), cfg)
        ok, detail = check(sc.name, res, sc.target)
        rows.append((f"{sc.sentence}/{sc.name}", ok, f"{sc.description} — {detail}"))
        save_outputs(res, d, sc.name, f"[{sc.sentence}] {sc.description}")
    print(f"합성 음성, 결과 JSON과 그림: {out}\n")
    sys.exit(0 if _print_table(rows) else 1)


def cmd_make_testdata(a):
    from .synth import DEFAULT_TESTDATA_DIR, export_testdata

    out = Path(a.out) if a.out else DEFAULT_TESTDATA_DIR
    files = export_testdata(out, DEFAULT.sr)
    print(f"합성 음성 {len(files)}개와 truth.json, manifest.json을 썼어요: {out}")


def cmd_praat_check(a):
    """Praat(Parselmouth) 피치와 대조한다. 개발용이며 앱에는 들어가지 않는다 (설계 13.1)."""
    try:
        import parselmouth
    except ImportError:
        print("parselmouth가 없어요: pip install praat-parselmouth")
        sys.exit(2)
    from .pitch import track_pitch

    cfg = DEFAULT
    x = load_audio(a.audio, cfg)
    n = frame_count(len(x), cfg.hop)
    sil = silence_mask(intensity_db(x, cfg.intensity_win, cfg.hop, n), cfg)
    ours, _ = track_pitch(x, cfg, n, sil)
    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=cfg.sr)
    pp = snd.to_pitch_ac(time_step=cfg.hop / cfg.sr, pitch_floor=cfg.f0_min, pitch_ceiling=cfg.f0_max)
    times = np.arange(n) * cfg.hop / cfg.sr
    praat = np.array([pp.get_value_at_time(t) for t in times], dtype=float)
    praat[praat == 0] = np.nan
    both = ~np.isnan(ours) & ~np.isnan(praat)
    either = ~np.isnan(ours) | ~np.isnan(praat)
    err = np.abs(12 * np.log2(ours[both] / praat[both]))
    only_ours = int((~np.isnan(ours) & np.isnan(praat)).sum())
    only_praat = int((np.isnan(ours) & ~np.isnan(praat)).sum())
    print(f"유성 판정 일치: {np.mean(~np.isnan(ours[either]) == ~np.isnan(praat[either])):.2%} "
          f"(둘 다 유성 {both.sum()}, 시제품만 유성 {only_ours}, Praat만 유성 {only_praat} 프레임)")
    if both.any():
        print(f"반음 차이 평균: {np.mean(err[err <= 1]):.3f}, 1반음 넘게 다른 프레임: {np.mean(err > 1):.2%}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="trainer_proto", description="Language Trainer 0단계 시제품")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("analyze", help="원어민 구간의 음절과 쉼을 보여 준다")
    s.add_argument("native")
    s.add_argument("--ref-start", type=float)
    s.add_argument("--ref-end", type=float)
    s.add_argument("--out", default="out")
    s.set_defaults(fn=cmd_analyze)

    s = sub.add_parser("compare", help="사용자 녹음을 원어민 구간과 비교한다")
    s.add_argument("native")
    s.add_argument("learner")
    s.add_argument("--tonal", action="store_true", help="성조 비교를 켠다")
    s.add_argument("--ref-start", type=float)
    s.add_argument("--ref-end", type=float)
    s.add_argument("--out", default="out")
    s.add_argument("--name")
    s.set_defaults(fn=cmd_compare)

    s = sub.add_parser("evaluate", help="실제 녹음으로 시험 행렬을 돌린다 (manifest.json)")
    s.add_argument("manifest")
    s.add_argument("--out", default="out/evaluate")
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("synth", help="합성 음성으로 시험 행렬을 돌린다")
    s.add_argument("--out", default="out/synth")
    s.set_defaults(fn=cmd_synth)

    s = sub.add_parser("make-testdata", help="시험용 합성 음성을 testdata/synthetic에 다시 만든다")
    s.add_argument("--out", help="기본값: 저장소의 testdata/synthetic")
    s.set_defaults(fn=cmd_make_testdata)

    s = sub.add_parser("praat-check", help="피치 추출 결과를 Praat와 대조한다")
    s.add_argument("audio")
    s.set_defaults(fn=cmd_praat_check)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
