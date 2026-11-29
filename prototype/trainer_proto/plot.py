"""결과 그림 (설계 10장 결과 화면을 확인하기 위한 개발용 그림)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from .analysis import Analysis  # noqa: E402
from .compare import KINDS, CompareResult  # noqa: E402

_KOREAN_FONTS = ["NanumGothic", "NanumBarunGothic", "Noto Sans CJK KR", "Noto Sans KR",
                 "Malgun Gothic", "AppleGothic", "Apple SD Gothic Neo"]
_font_ready = None

REF_C, USR_C, BAD_C = "#2b6cb0", "#dd6b20", "#c53030"


def _setup_font() -> bool:
    global _font_ready
    if _font_ready is None:
        names = {f.name for f in font_manager.fontManager.ttflist}
        _font_ready = False
        for n in _KOREAN_FONTS:
            if n in names:
                plt.rcParams["font.family"] = n
                _font_ready = True
                break
        plt.rcParams["axes.unicode_minus"] = False
        if not _font_ready:
            print("알림: 한글 글꼴을 찾지 못해 그림의 한글이 깨질 수 있습니다 (예: 나눔고딕 설치).")
    return _font_ready


def _syllable_axes(ax, ref: Analysis, label=True):
    t = ref.hop_s
    for p0, p1 in ref.pauses:
        ax.axvspan(p0 * t, p1 * t, color="#e2e8f0", zorder=0)
    for k, (s, e) in enumerate(ref.syllables):
        ax.axvline(s * t, color="#a0aec0", lw=0.8, zorder=1)
        ax.axvline(e * t, color="#a0aec0", lw=0.8, zorder=1)
        if label:
            ax.text((s + e) / 2 * t, 1.02, str(k + 1), transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=9, color="#4a5568")


def plot_reference(ref: Analysis, path, title: str = "원어민 구간 분석") -> None:
    _setup_font()
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    t = ref.times
    x_t = np.arange(len(ref.x)) / ref.cfg.sr
    axes[0].plot(x_t, ref.x, color="#718096", lw=0.4)
    axes[0].set_ylabel("파형")
    axes[1].plot(t, ref.smooth_db, color="#4a5568", lw=1)
    axes[1].scatter(np.array(ref.nuclei) * ref.hop_s, ref.smooth_db[ref.nuclei], color=BAD_C, s=14, zorder=3,
                    label="음절 중심")
    axes[1].set_ylabel("음량(dB)")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[2].plot(t, ref.st, color=REF_C, lw=1.5, label="피치")
    axes[2].plot(t, ref.trend, color=REF_C, lw=1, ls="--", label="추세선")
    axes[2].set_ylabel("반음")
    axes[2].legend(loc="lower right", fontsize=8)
    for ax in axes:
        _syllable_axes(ax, ref, label=ax is axes[0])
    axes[-1].set_xlabel("원어민 시간(초)  ·  숫자는 음절 번호, 회색은 쉼")
    fig.suptitle(f"{title}  (음절 {len(ref.syllables)}개, 쉼 {len(ref.pauses)}개)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_result(res: CompareResult, path, title: str = "") -> None:
    _setup_font()
    ref = res.ref
    hop = ref.hop_s
    if not res.ok:
        fig, ax = plt.subplots(figsize=(10, 2.5))
        ax.axis("off")
        ax.text(0.02, 0.6, f"{title}\n비교하지 않음: {res.failure}\n" + "\n".join(res.messages),
                fontsize=11, va="center")
        fig.savefig(path, dpi=110)
        plt.close(fig)
        return
    n = len(ref.syllables)
    mids = np.array([(s + e) / 2 * hop for s, e in ref.syllables])
    width = np.array([(e - s) * hop for s, e in ref.syllables]) * 0.35
    text_h = max(0.5, 0.3 * len(res.flags))
    fig = plt.figure(figsize=(13, 11.5 + text_h))
    gs = fig.add_gridspec(6, 1, height_ratios=[0.8, 1.6, 1, 1, 1.2, text_h])
    axes = [fig.add_subplot(gs[i]) for i in range(5)]
    for ax in axes[1:]:
        ax.sharex(axes[0])
    flagged = {}
    for f in res.flags:
        if f.syllable is not None:
            flagged.setdefault(f.kind, set()).add(f.syllable)

    ax = axes[0]
    ax.plot(np.arange(len(ref.x)) / ref.cfg.sr, ref.x, color="#718096", lw=0.4)
    ax.set_ylabel("원어민 파형")
    ax.set_yticks([])

    ax = axes[1]
    ax.plot(ref.times, ref.st, color=REF_C, lw=1.8, label="원어민")
    ax.plot(ref.times, res.curves["usr_st_on_ref"], color=USR_C, lw=1.5, label="사용자 (원어민 시간축)")
    if "tone" in flagged:
        for k in flagged["tone"]:
            s, e = ref.syllables[k]
            ax.axvspan(s * hop, e * hop, color=BAD_C, alpha=0.12, zorder=0)
    ax.set_ylabel("음높이(반음)")
    ax.legend(loc="lower left", fontsize=8, ncol=2)

    ax = axes[2]
    vr = [res.syllables[k].get("dur_ref_s", 0) for k in range(n)]
    vu = [res.syllables[k].get("dur_user_s", 0) for k in range(n)]
    tot_r, tot_u = sum(vr) or 1, sum(vu) or 1
    ax.bar(mids - width / 2, np.array(vr) / tot_r, width, color=REF_C, label="원어민")
    bars = ax.bar(mids + width / 2, np.array(vu) / tot_u, width, color=USR_C, label="사용자")
    for k in flagged.get("length", set()) | flagged.get("epenthesis", set()):
        bars[k].set_edgecolor(BAD_C)
        bars[k].set_linewidth(2)
    for k in flagged.get("epenthesis", set()):
        ax.text(mids[k], 0.98, "모음 삽입", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=8, color=BAD_C)
    ax.set_ylabel("음절 길이\n(전체 대비)")
    ax.legend(loc="upper left", fontsize=8, ncol=2)

    ax = axes[3]
    pr = [res.syllables[k].get("prominence_ref", 0) for k in range(n)]
    pu = [res.syllables[k].get("prominence_user", 0) for k in range(n)]
    ax.bar(mids - width / 2, pr, width, color=REF_C)
    ax.bar(mids + width / 2, pu, width, color=USR_C)
    for pos in res.stress.get("positions", []):
        ax.text(mids[pos["ref_top"]] - width[pos["ref_top"]] / 2, max(pr) * 1.05, "★", ha="center",
                color=REF_C, fontsize=10)
        ax.text(mids[pos["user_top"]] + width[pos["user_top"]] / 2, max(pr) * 1.05, "★", ha="center",
                color=USR_C, fontsize=10)
    ax.axhline(0, color="#a0aec0", lw=0.8)
    ax.set_ylabel("두드러짐\n(★ 가장 강함)")

    ax = axes[4]
    ax.plot(ref.times, res.curves.get("diff_ratio", np.full(ref.n_frames, np.nan)), color="#4a5568", lw=1)
    dr = np.array([res.syllables[k].get("diff_ratio", np.nan) for k in range(n)])
    colors = [BAD_C if k in flagged.get("diff", set()) else "#a0aec0" for k in range(n)]
    ax.bar(mids, dr, width * 2, color=colors, alpha=0.5)
    for f in res.flags:
        if f.kind in ("extra_sound", "missing_sound") and f.ref_time:
            ax.axvspan(*f.ref_time, color="#805ad5" if f.kind == "extra_sound" else "#d69e2e", alpha=0.25)
        if f.kind in ("missing_pause", "extra_pause", "linking", "pause_length") and f.ref_time:
            x = (f.ref_time[0] + f.ref_time[1]) / 2
            ax.annotate(KINDS[f.kind], (x, 0.02), xycoords=("data", "axes fraction"), fontsize=8,
                        color=BAD_C, ha="center", rotation=90, va="bottom")
    ax.set_ylabel("음색 거리\n(무작위 쌍 대비)")
    ax.set_xlabel("원어민 시간(초)  ·  보라: 더해진 소리, 노랑: 빠진 소리, 회색 띠: 쉼")
    for a in axes:
        _syllable_axes(a, ref, label=a is axes[0])
        a.tick_params(labelsize=8)

    txt = fig.add_subplot(gs[5])
    txt.axis("off")
    lines = [f"• [{KINDS[f.kind]}] {f.message}" for f in res.flags]
    txt.text(0.0, 1.0, "\n".join(lines) if lines else "• 표시할 차이가 없어요.", va="top", fontsize=9.5,
             linespacing=1.7, transform=txt.transAxes)
    it = res.intonation
    head = (f"{title}\nVTLN 배율 {res.alignment['alpha']:.3f} · 정렬 비용 비 {res.alignment['cost_ratio']:.2f} · "
            f"높낮이 폭 {it['range_ratio']:.0%} · 흐름 상관 {it['shape_corr']:.2f} · "
            f"속도 {res.rhythm['speed_overall']:.2f}/{res.rhythm['speed_articulation']:.2f}")
    fig.suptitle(head, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
