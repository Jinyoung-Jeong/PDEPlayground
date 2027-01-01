"""Plot mean errors and paired differences for the 30 matched 30k fits.
OpenAI Codex assisted with this analysis and plot.
"""
from pathlib import Path
import csv
import json
import statistics as stats

from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

base = Path(__file__).resolve().parents[1] / "artifacts" / "hw2_005" / "study30"
out = base / "results"
budgets = (1, 3, 10, 30, 100)
groups = ("mlp", "hybrid")
colors = ("#1b5a99", "#ca5321")
ink = "#122f46"
muted = "#4f6375"


def read_scores():
    data = {}
    for row in json.loads((base / "manifest.json").read_text(encoding="utf-8")):
        group, pct, seed = (row[k] for k in ("group", "percent", "seed"))
        if group not in groups:
            continue
        path = Path(row["path"])
        v = json.loads((path / "result.json").read_text(encoding="utf-8"))
        assert (v["group"], v["percent"], v["seed"]) == (group, pct, seed)
        assert v["updates"] == 30000 and v["activation"] == "tanh"
        assert (path / "model_30000.pt").is_file() and (path / "prediction.npz").is_file()
        assert (group, pct, seed) not in data
        data[group, pct, seed] = v
    assert len(data) == 30
    with (out / "summary.csv").open(encoding="utf-8-sig") as f:
        summary = {(r["group"], int(r["percent"])): r for r in csv.DictReader(f)}
    for g in groups:
        for p in budgets:
            for k in ("interp", "future"):
                z = [100 * data[g, p, s][k] for s in (17, 29, 43)]
                r = summary[g, p]
                assert abs(stats.mean(z) - float(r[k + "_pct"])) < 1e-5
                assert abs(stats.stdev(z) - float(r[k + "_pct_sd"])) < 1e-5
    return data


def plot():
    data = read_scores()
    families = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family": next(f for f in ("Malgun Gothic", "Noto Sans CJK KR", "AppleGothic") if f in families),
                         "font.size": 11, "axes.unicode_minus": False, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(13.6, 7.35), facecolor="white")
    fig.text(.045, .924, "학습 데이터 비율에 따른 보간·외삽 오차", size=21, weight="bold", color=ink)
    fig.text(.046, .868, "Tanh  ·  30,000회 학습  ·  시드 17, 29, 43의 평균 ± 표본 표준편차  ·  오차가 낮을수록 좋음", size=11, color=muted)
    markers = ("o", "D")
    fig.legend([Line2D([], [], color=c, marker=m, lw=2.4, ms=7) for c,m in zip(colors,markers)],
               ["MLP (Data only)", "Hybrid (Data + Physics)"], frameon=False, loc="upper right",
               bbox_to_anchor=(.963, .979), fontsize=11.5)
    for col, (metric, title, bounds, ticks) in enumerate([
        ("interp", "보간   |   0.05–7초 미관측 좌표", (15, 40), range(15, 41, 5)),
        ("future", "외삽   |   7.05–10초 전체 격자", (25, 100), [25, 40, 55, 70, 85, 100])
    ]):
        left = .091 + .486 * col
        ax = fig.add_axes([left, .365, .385, .363])
        ax.set_title(title, loc="left", color=ink, weight="bold", fontsize=14, pad=16)
        ax.set_xscale("log")
        ax.set_xticks(budgets, [f"{p}%" for p in budgets])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set(xlim=(.68, 147), ylim=bounds, yticks=list(ticks))
        ax.tick_params(length=0, pad=7, colors=muted)
        ax.grid(axis="y", color="#dce5eb", lw=.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c5d3dc")
        ax.set_ylabel("상대 L₂ 오차 (%)", color=muted, labelpad=6)
        means = []
        for g, color, marker in zip(groups, colors, markers):
            scores = [[100 * data[g,p,s][metric] for s in (17,29,43)] for p in budgets]
            avg = [stats.mean(v) for v in scores]
            means.append(avg)
            ax.errorbar(budgets, avg, yerr=[stats.stdev(v) for v in scores], color=color, lw=2.3,
                        marker=marker, ms=7, capsize=4.5, elinewidth=1.3, markeredgecolor="white",
                        markeredgewidth=1.1, zorder=4)
        for j, label in enumerate(("MLP", "Hybrid", "차이")):
            y = .253 - .045*j
            fig.text(left-.004, y, label, color=colors[j] if j<2 else ink, weight="bold", ha="right", va="center")
            for i, p in enumerate(budgets):
                x = fig.transFigure.inverted().transform(ax.transData.transform((p,bounds[0])))[0]
                diff = means[1][i]-means[0][i]
                val = f"{means[j][i]:.2f}" if j<2 else f"{diff:+.2f}"
                c = ink if j<2 else colors[int(diff<0)]
                fig.text(x, y, val, ha="center", va="center", weight="normal" if j<2 else "bold", color=c)
    fig.add_artist(Line2D([.045,.957],[.121,.121],transform=fig.transFigure,color="#c5d3dc",lw=1))
    fig.text(.045,.078,"차이 = Hybrid - MLP (%p)   ·   음수이면 Hybrid가 더 정확합니다.   ·   가로축은 로그 눈금이며 두 패널의 세로축 범위는 다릅니다.",color=muted,fontsize=10.3)
    fig.text(.045,.033,"100% = 56,000점   ·   고정 가중치 Hybrid   ·   FVM 기준 상대 L₂",color=muted,fontsize=9.5)
    fig.text(.957,.033,"그래프 작성 지원  ·  OpenAI Codex",color=muted,fontsize=9,ha="right")
    for ext in ("png", "pdf"):
        fig.savefig(out / ("mlp_hybrid_budgets." + ext), dpi=125, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
