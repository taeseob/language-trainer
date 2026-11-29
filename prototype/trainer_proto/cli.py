"""명령줄 도구 `trainer-proto`.

설치: pip install -e prototype   (저장소 최상위에서)
설치하지 않고 쓸 때: prototype 폴더에서 python -m trainer_proto ...
사용법과 절차: docs/runbook.md

종료 코드
  0  성공 (evaluate, synth는 모든 항목 통과)
  1  시험 실패 (evaluate, synth에서 통과하지 못한 항목이 있음)
  2  입력 오류 (파일 없음, 잘못된 인자, 설정, manifest)
  3  비교하지 않음 (compare에서 품질 검사나 정렬 신뢰도를 통과하지 못한 녹음이 있음)
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .config import DEFAULT
from .overrides import ConfigError, apply_overrides, config_as_dict

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_COMPARED = 0, 1, 2, 3

EPILOG = """예:
  trainer-proto analyze native.mp3 --ref-start 12.3 --ref-end 15.8
  trainer-proto compare native.mp3 take1.wav take2.wav --ref-start 12.3 --ref-end 15.8 --tonal
  trainer-proto evaluate recordings/manifest.json --no-plot
  trainer-proto compare native.wav take.wav --set diff_z_min=2.0
  trainer-proto synth --no-plot
  trainer-proto config

종료 코드: 0 성공, 1 시험 실패, 2 입력 오류, 3 비교하지 않음
자세한 절차: docs/runbook.md"""


class CliError(Exception):
    """사용자에게 보여 줄 입력 오류 (종료 코드 2)."""


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


def _load(path, cfg, start=None, end=None) -> np.ndarray:
    """오디오를 불러온다. libsndfile이 못 읽는 형식(m4a 등)은 ffmpeg로 바꿔 읽고 알림을 낸다."""
    from .fileio import AudioReadError, load_audio

    p = Path(path)
    if not p.exists():
        raise CliError(f"파일을 찾을 수 없어요: {p}")
    if start is not None and end is not None and end <= start:
        raise CliError(f"--ref-end({end})가 --ref-start({start})보다 커야 해요")
    try:
        x = load_audio(p, cfg, start, end, notify=_err)
    except AudioReadError as e:
        raise CliError(f"오디오를 읽을 수 없어요: {e}") from None
    if len(x) < cfg.sr * 0.3:
        raise CliError(f"오디오가 너무 짧아요(0.3초 미만): {p}")
    return x


def _parse_bounds(text: str | None):
    if not text:
        return None
    try:
        b = sorted(float(v) for v in text.split(",") if v.strip())
    except ValueError:
        raise CliError(f"--bounds는 쉼표로 구분한 초 단위 숫자여야 해요: {text}") from None
    if len(b) < 2:
        raise CliError("--bounds에는 경계가 2개 이상 필요해요 (음절 n개 = 경계 n+1개)")
    return b


def _snap_hints(path, cfg, start, end) -> list[str]:
    """구간 경계가 말소리 중간이면 가까운 무음 지점을 제안한다 (설계 5.1)."""
    from .features import frame_count, intensity_db
    from .segments import silence_mask

    if start is None and end is None:
        return []
    x = _load(path, cfg)
    n = frame_count(len(x), cfg.hop)
    sil = silence_mask(intensity_db(x, cfg.intensity_win, cfg.hop, n), cfg)
    hop_s = cfg.hop / cfg.sr
    idx = np.flatnonzero(sil)
    hints = []
    for label, t in (("시작", start), ("끝", end)):
        if t is None or not len(idx):
            continue
        k = int(round(t / hop_s))
        if 0 <= k < n and not sil[k]:
            near = idx[np.argmin(np.abs(idx - k))] * hop_s
            if abs(near - t) <= 0.5:
                hints.append(f"알림: 구간 {label}({t:.2f}초)이 말소리 중간이에요. "
                             f"{near:.2f}초(무음)로 옮기면 정렬이 안정돼요.")
    return hints


def _reference(a, cfg):
    """원어민 구간을 불러와 분석한다. 알림은 stderr로 낸다."""
    from .analysis import analyze_reference, set_syllable_bounds

    if a.ref_start is not None and a.ref_end is not None and a.ref_end <= a.ref_start:
        raise CliError(f"--ref-end({a.ref_end})가 --ref-start({a.ref_start})보다 커야 해요")
    bounds = _parse_bounds(getattr(a, "bounds", None))
    for h in _snap_hints(a.native, cfg, a.ref_start, a.ref_end):
        _err(h)
    x = _load(a.native, cfg, a.ref_start, a.ref_end)
    dur = len(x) / cfg.sr
    if dur > cfg.max_segment_s:
        _err(f"알림: 원어민 구간이 {dur:.1f}초예요. 설계상 최대 {cfg.max_segment_s:.0f}초라 "
             "--ref-start, --ref-end로 문장 하나 정도로 줄이는 게 좋아요.")
    ref = analyze_reference(x, cfg)
    if bounds:
        set_syllable_bounds(ref, bounds)
    if not ref.quality.ok:
        _err("알림(원어민 음원): " + " ".join(ref.quality.messages) + " 비교가 부정확할 수 있어요.")
    if not ref.syllables:
        raise CliError("원어민 구간에서 음절을 찾지 못했어요. 구간과 음량을 확인해 주세요.")
    return ref


def _bounds_text(ref) -> str:
    t = ref.hop_s
    pts = [s * t for s, _ in ref.syllables] + [ref.syllables[-1][1] * t]
    return ",".join(f"{v:.2f}" for v in pts)


# ---------------------------------------------------------------- 명령

def cmd_analyze(a, cfg) -> int:
    ref = _reference(a, cfg)
    t = ref.hop_s
    info = {
        "native": str(a.native),
        "duration_s": round(ref.n_frames * t, 3),
        "syllables": [[round(s * t, 3), round(e * t, 3)] for s, e in ref.syllables],
        "pauses": [[round(s * t, 3), round(e * t, 3)] for s, e in ref.pauses],
        "bounds": _bounds_text(ref),
        "quality_issues": ref.quality.issues,
    }
    png = None
    if not a.no_plot:
        from .plot import plot_reference

        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        png = out / f"{Path(a.native).stem}_reference.png"
        plot_reference(ref, png, f"원어민 구간 분석: {Path(a.native).name}")
        info["plot"] = str(png)
    if a.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return EXIT_OK
    print(f"음절 {len(ref.syllables)}개 (시간은 구간 시작 기준):")
    for k, (s, e) in enumerate(ref.syllables):
        print(f"  {k + 1:2d}번째 음절  {s * t:6.2f}–{e * t:6.2f}초")
    for s, e in ref.pauses:
        print(f"  쉼           {s * t:6.2f}–{e * t:6.2f}초")
    print(f"경계 (--bounds에 그대로 쓸 수 있어요): {info['bounds']}")
    if png:
        print(f"그림: {png}")
    return EXIT_OK


def cmd_compare(a, cfg) -> int:
    from .compare import CompareOptions, compare
    from .report import save_outputs, summary_text

    ref = _reference(a, cfg)
    learners = [Path(p) for p in a.learner]
    for p in learners:  # 오래 걸리는 비교를 시작하기 전에 파일부터 확인
        if not p.exists():
            raise CliError(f"파일을 찾을 수 없어요: {p}")
    rows, js = [], []
    for k, lp in enumerate(learners):
        res = compare(ref, _load(lp, cfg), CompareOptions(tonal=a.tonal), cfg)
        paths = {}
        if not a.no_save:
            name = lp.stem if len(learners) == 1 or lp.stem not in [q.stem for q in learners[:k]] else f"{lp.stem}_{k + 1}"
            paths = save_outputs(res, Path(a.out), name, f"{Path(a.native).name} ↔ {lp.name}", plot=not a.no_plot)
        if a.json:
            js.append({"learner": str(lp), "files": {k2: str(v) for k2, v in paths.items()}, **res.to_json()})
        else:
            if len(learners) > 1:
                print(f"\n== {lp.name}")
            print(summary_text(res))
            for k2, v in paths.items():
                print(f"{'결과' if k2 == 'json' else '그림'}: {v}")
        problems = [f for f in res.flags if f.kind != "speed"] if res.ok else []
        rows.append((lp.name, res, len(problems)))
    if a.json:
        print(json.dumps({"native": str(a.native), "tonal": a.tonal, "results": js}, ensure_ascii=False, indent=2))
    elif len(rows) > 1:
        print("\n요약")
        w = max(len(r[0]) for r in rows) + 2
        print(f"  {'파일':<{w}} {'결과':<8} {'표시':>4}  {'전체 속도':>8}  {'조음 속도':>8}")
        for name, res, n in rows:
            if res.ok:
                print(f"  {name:<{w}} {'비교함':<8} {n:>4}  {res.rhythm['speed_overall']:>8.2f}  "
                      f"{res.rhythm['speed_articulation']:>8.2f}")
            else:
                print(f"  {name:<{w}} {'비교 안 함':<8} {'-':>4}  ({res.failure})")
    return EXIT_OK if all(r[1].ok for r in rows) else EXIT_NOT_COMPARED


def _print_table(rows) -> bool:
    w = max(len(r[0]) for r in rows) + 2
    passed = sum(1 for r in rows if r[1])
    for name, ok, detail in rows:
        print(f"  {'통과' if ok else '실패'}  {name:<{w}} {detail}")
    print(f"\n통과 {passed} / {len(rows)}")
    return passed == len(rows)


def cmd_evaluate(a, cfg) -> int:
    from .evaluation import evaluate_manifest, load_manifest

    load_manifest(a.manifest)  # 형식 오류를 먼저 알린다

    def progress(r):
        if not a.json:
            print(f"  {'통과' if r.passed else '실패'}  {r.name} ({r.scenario}) {r.detail}", flush=True)

    out = None if a.no_save else Path(a.out)
    results = evaluate_manifest(a.manifest, cfg, out, plot=not a.no_plot, on_result=progress, notify=_err)
    passed = sum(r.passed for r in results)
    if a.json:
        print(json.dumps({"passed": passed, "total": len(results),
                          "cases": [r.__dict__ for r in results]}, ensure_ascii=False, indent=2))
    else:
        print(f"\n통과 {passed} / {len(results)}")
        if out is not None:
            print(f"결과: {out}")
    return EXIT_OK if passed == len(results) else EXIT_FAIL


def cmd_synth(a, cfg) -> int:
    from .analysis import analyze_reference
    from .compare import CompareOptions, compare
    from .evaluation import check
    from .fileio import write_audio
    from .report import save_outputs
    from .synth import render_learner, render_native, scenarios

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
            if not a.no_plot:
                from .plot import plot_reference

                plot_reference(refs[sc.sentence], d / "native_reference.png", f"합성 원어민 ({sc.sentence})")
        y, _ = render_learner(sc, cfg.sr)
        write_audio(d / f"{sc.name}.wav", y, cfg.sr)
        res = compare(refs[sc.sentence], y, CompareOptions(tonal=sc.sentence == "tonal"), cfg)
        ok, detail = check(sc.name, res, sc.target)
        rows.append((f"{sc.sentence}/{sc.name}", ok, f"{sc.description} — {detail}"))
        save_outputs(res, d, sc.name, f"[{sc.sentence}] {sc.description}", plot=not a.no_plot)
    print(f"합성 음성과 결과: {out}\n")
    return EXIT_OK if _print_table(rows) else EXIT_FAIL


def cmd_make_testdata(a, cfg) -> int:
    from .synth import DEFAULT_TESTDATA_DIR, export_testdata

    if a.out:
        out = Path(a.out)
    else:
        if not DEFAULT_TESTDATA_DIR.parent.parent.joinpath("prototype").is_dir():
            raise CliError("저장소 밖에 설치된 것 같아요. --out으로 폴더를 지정해 주세요 "
                           "(저장소에서 pip install -e prototype로 설치하면 기본 위치를 쓸 수 있어요).")
        out = DEFAULT_TESTDATA_DIR
    files = export_testdata(out, cfg.sr)
    print(f"합성 음성 {len(files)}개와 truth.json, manifest.json을 썼어요: {out}")
    return EXIT_OK


def cmd_config(a, cfg) -> int:
    d = config_as_dict(cfg)
    if a.json:
        print(json.dumps(d, ensure_ascii=False, indent=2))
        return EXIT_OK
    base = config_as_dict(DEFAULT)
    w = max(len(k) for k in d) + 2
    for k, v in d.items():
        mark = "  (바뀜, 기본값 {})".format(base[k]) if v != base[k] else ""
        print(f"{k:<{w}} = {v}{mark}")
    print("\n설명은 prototype/trainer_proto/config.py, 바꾸는 법은 docs/runbook.md를 보세요.")
    return EXIT_OK


def cmd_praat_check(a, cfg) -> int:
    """Praat(Parselmouth) 피치와 대조한다. 개발용이며 앱에는 들어가지 않는다 (설계 13.1)."""
    try:
        import parselmouth
    except ImportError:
        raise CliError("parselmouth가 없어요: pip install praat-parselmouth "
                       '(또는 pip install -e "prototype[praat]")') from None
    from .features import frame_count, intensity_db
    from .pitch import track_pitch
    from .segments import silence_mask

    x = _load(a.audio, cfg)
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
    only_ours = int((~np.isnan(ours) & np.isnan(praat)).sum())
    only_praat = int((np.isnan(ours) & ~np.isnan(praat)).sum())
    agree = float(np.mean(~np.isnan(ours[either]) == ~np.isnan(praat[either]))) if either.any() else 1.0
    print(f"유성 판정 일치: {agree:.2%} (둘 다 유성 {both.sum()}, 시제품만 유성 {only_ours}, "
          f"Praat만 유성 {only_praat} 프레임)")
    if both.any():
        err = np.abs(12 * np.log2(ours[both] / praat[both]))
        small = err[err <= 1]
        print(f"반음 차이 평균: {small.mean() if len(small) else float('nan'):.3f}, "
              f"1반음 넘게 다른 프레임: {np.mean(err > 1):.2%}")
    return EXIT_OK


# ---------------------------------------------------------------- 인자

class _Formatter(argparse.RawDescriptionHelpFormatter):
    def add_usage(self, usage, actions, groups, prefix=None):
        # argparse는 하위 명령 이름을 만들 때 prefix=""로 부른다. 그때는 그대로 둔다.
        return super().add_usage(usage, actions, groups, "사용법: " if prefix is None else prefix)


_ARGPARSE_KO = [
    ("the following arguments are required: ", "다음 인자가 필요해요: "),
    ("unrecognized arguments: ", "알 수 없는 인자: "),
    ("invalid choice: ", "없는 명령이에요: "),
    ("(choose from ", "(가능: "),
    ("expected one argument", "값이 하나 필요해요"),
    ("invalid float value: ", "숫자가 아니에요: "),
    ("argument ", "인자 "),
]


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        for en, ko in _ARGPARSE_KO:
            message = message.replace(en, ko)
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"오류: {message}\n도움말: {self.prog} -h\n")


def _korean(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """argparse 기본 문구를 한국어로 바꾼다."""
    parser._positionals.title = "인자"
    parser._optionals.title = "옵션"
    parser.add_argument("-h", "--help", action="help", help="이 도움말을 보여 준다")
    return parser


def build_parser() -> argparse.ArgumentParser:
    settings = argparse.ArgumentParser(add_help=False)
    g = settings.add_argument_group("파라미터")
    g.add_argument("--set", action="append", default=[], metavar="이름=값",
                   help="파라미터를 바꾼다. 여러 번 쓸 수 있다 (예: --set diff_z_min=2.0)")
    g.add_argument("--config", metavar="파일.json", help="파라미터를 JSON 파일로 바꾼다 (--set보다 먼저 적용)")

    segment = argparse.ArgumentParser(add_help=False)
    g = segment.add_argument_group("원어민 구간")
    g.add_argument("--ref-start", type=float, metavar="초", help="원어민 파일에서 쓸 구간의 시작")
    g.add_argument("--ref-end", type=float, metavar="초", help="원어민 파일에서 쓸 구간의 끝")
    g.add_argument("--bounds", metavar="초,초,...",
                   help="고친 음절 경계 (구간 시작 기준, analyze가 보여 주는 값). 음절 n개면 경계 n+1개")

    p = _korean(_Parser(
        prog="trainer-proto", add_help=False, formatter_class=_Formatter, epilog=EPILOG,
        description="Language Trainer 0단계 시제품: 원어민 음성과 내 녹음을 소리만으로 비교한다."))
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}", help="버전을 보여 준다")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="<명령>", title="명령")
    _add = sub.add_parser

    def add_parser(name, **kw):
        return _korean(_add(name, add_help=False, formatter_class=_Formatter, **kw))

    sub.add_parser = add_parser

    s = sub.add_parser("analyze", parents=[settings, segment], help="원어민 구간의 음절과 쉼을 보여 준다",
                       description="원어민 구간을 분석해 음절 번호, 쉼, 고칠 수 있는 경계를 보여 준다.")
    s.add_argument("native", help="원어민 음성 파일 (wav, mp3 등. ffmpeg가 있으면 m4a 등도 자동 변환)")
    s.add_argument("--out", default="out", metavar="폴더", help="그림을 쓸 폴더 (기본: out)")
    s.add_argument("--no-plot", action="store_true", help="그림을 만들지 않는다")
    s.add_argument("--json", action="store_true", help="결과를 JSON으로 출력한다")
    s.set_defaults(fn=cmd_analyze)

    s = sub.add_parser("compare", parents=[settings, segment], help="내 녹음을 원어민 구간과 비교한다",
                       description="내 녹음을 원어민 구간과 비교해 글, JSON, 그림으로 결과를 낸다. "
                                   "녹음 파일을 여러 개 주면 하나씩 비교하고 요약표를 보여 준다.")
    s.add_argument("native", help="원어민 음성 파일 (wav, mp3 등. ffmpeg가 있으면 m4a 등도 자동 변환)")
    s.add_argument("learner", nargs="+", help="내 녹음 파일 (여러 개 가능, 형식은 원어민 파일과 같음)")
    s.add_argument("--tonal", action="store_true", help="성조 비교를 켠다 (성조 언어일 때)")
    s.add_argument("--out", default="out", metavar="폴더", help="결과를 쓸 폴더 (기본: out)")
    s.add_argument("--no-plot", action="store_true", help="그림을 만들지 않는다")
    s.add_argument("--no-save", action="store_true", help="결과 파일을 쓰지 않는다")
    s.add_argument("--json", action="store_true", help="결과를 JSON으로 출력한다")
    s.set_defaults(fn=cmd_compare)

    s = sub.add_parser("evaluate", parents=[settings], help="manifest로 시험 행렬을 돌린다",
                       description="manifest.json에 적은 녹음들로 설계 13.1 시험 행렬을 돌리고 통과/실패를 보여 준다.")
    s.add_argument("manifest", help="manifest.json 경로 (형식: docs/runbook.md)")
    s.add_argument("--out", default="out/evaluate", metavar="폴더", help="결과를 쓸 폴더 (기본: out/evaluate)")
    s.add_argument("--no-plot", action="store_true", help="그림을 만들지 않는다 (빠름)")
    s.add_argument("--no-save", action="store_true", help="결과 파일을 쓰지 않는다")
    s.add_argument("--json", action="store_true", help="결과를 JSON으로 출력한다")
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("synth", parents=[settings], help="합성 음성으로 시험 행렬을 돌린다",
                       description="합성 음성을 만들어 시험 행렬을 돌린다. 파라미터를 바꾼 뒤 회귀 확인용으로 쓴다.")
    s.add_argument("--out", default="out/synth", metavar="폴더", help="합성 음성과 결과를 쓸 폴더 (기본: out/synth)")
    s.add_argument("--no-plot", action="store_true", help="그림을 만들지 않는다 (빠름)")
    s.set_defaults(fn=cmd_synth)

    s = sub.add_parser("make-testdata", help="시험용 합성 음성을 testdata/synthetic에 다시 만든다",
                       description="합성기를 고친 뒤 testdata/synthetic을 다시 만든다.")
    s.add_argument("--out", metavar="폴더", help="쓸 폴더 (기본: 저장소의 testdata/synthetic)")
    s.set_defaults(fn=cmd_make_testdata)

    s = sub.add_parser("config", parents=[settings], help="파라미터 목록과 현재 값을 보여 준다",
                       description="모든 파라미터와 현재 값을 보여 준다. --set, --config를 함께 주면 바뀐 값을 표시한다.")
    s.add_argument("--json", action="store_true", help="JSON으로 출력한다 (--config 파일의 틀로 쓸 수 있다)")
    s.set_defaults(fn=cmd_config)

    s = sub.add_parser("praat-check", parents=[settings], help="피치 추출 결과를 Praat와 대조한다",
                       description="시제품의 피치 추출 결과를 Praat와 대조한다. praat-parselmouth가 필요하다.")
    s.add_argument("audio", help="음성 파일")
    s.set_defaults(fn=cmd_praat_check)
    return p


def main(argv=None) -> int:
    from .evaluation import ManifestError
    from .fileio import AudioReadError

    args = build_parser().parse_args(argv)
    try:
        cfg = apply_overrides(DEFAULT, getattr(args, "set", None), getattr(args, "config", None))
        return args.fn(args, cfg)
    except (CliError, ConfigError, ManifestError) as e:
        _err(f"오류: {e}")
        return EXIT_USAGE
    except AudioReadError as e:  # evaluate 도중 읽지 못한 파일
        _err(f"오류: 오디오를 읽을 수 없어요: {e}")
        return EXIT_USAGE
    except KeyboardInterrupt:
        _err("중단했어요.")
        return 130
    except BrokenPipeError:
        # `trainer-proto config | head`처럼 출력을 받는 쪽이 먼저 닫힌 경우: 조용히 끝낸다
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        return 141


if __name__ == "__main__":
    sys.exit(main())
