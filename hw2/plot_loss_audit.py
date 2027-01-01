"""Read paired differences exported by loss_audit.py. All values are percentage points."""
# AI use: OpenAI Codex assisted with this comparison.
import csv
import numpy as np
from matplotlib.lines import Line2D

if __package__:
    from .design import OUT
    from .figures import plt, BLUE, RUST, SOFT, INK
else:
    from design import OUT
    from figures import plt, BLUE, RUST, SOFT, INK


def main():
    folder = OUT / "loss_audit"
    with (folder / "hybrid_minus_control.csv").open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    cases = ("without_pde", "without_ic", "without_bc", "data_10")
    labels = ("PDE", "IC", "BC", "PDE + IC + BC")
    styles = (("tanh", "Tanh", BLUE, .16), ("silu", "SiLU", RUST, -.16))
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 6.0))
    fig.subplots_adjust(left=.15, right=.97, top=.715, bottom=.18, wspace=.10)
    fig.text(.04, .914, "각 손실 항을 추가하면 두께 예측 오차가 어떻게 바뀔까?", weight="bold", size=18)
    fig.text(.04, .85, "10% 데이터  ·  전체 Hybrid 오차에서 해당 항을 제외한 모델의 오차를 뺀 값 (%p)  ·  왼쪽은 개선, 오른쪽은 악화", color=SOFT)
    handles = [Line2D([], [], marker="o", linestyle="", color=c, label=act)
               for _,act,c,_ in styles]
    fig.legend(handles=handles, frameon=False, loc="upper right", bbox_to_anchor=(.98,.972), ncol=2)
    for column, (key, title) in enumerate((("interp_pp", "보간"), ("future_pp", "외삽"))):
        ax = axes[column]
        ax.set_title(title, weight="bold", size=14, pad=14)
        ax.axvspan(-18, 0, color="#eff8f6")
        ax.axvspan(0, 14, color="#fff6ef")
        ax.axvline(0, color=INK, lw=1)
        ax.axhline(.5, color="#c6d1d1", lw=1)
        for i, case in enumerate(cases):
            for activation, _, color, offset in styles:
                v = np.array([float(r[key]) for r in rows if r["activation"]==activation and r["baseline"]==case])
                assert v.size == 3
                y = 3-i+offset
                ax.plot([min(v), max(v)], [y, y], color=color, alpha=.44, lw=2)
                ax.scatter(v, np.full_like(v, y), s=23, color=color, alpha=.55, lw=0)
                ax.scatter(v.mean(), y, color=color, edgecolors="white", linewidth=.8, s=86, zorder=3)
                right = v.mean() >= 0
                x = max(v)+.52 if right else min(v)-.52
                ax.text(x, y, f"{v.mean():+.2f}", color=color, va="center",
                        ha="left" if right else "right", size=10, weight="bold")
        ax.set(xlim=(-18,14), ylim=(-.55,3.55), xticks=range(-15,11,5))
        ax.set_yticks([3,2,1,0], labels=labels if column==0 else [""]*4, weight="bold")
        ax.tick_params(length=0, pad=8)
        ax.spines[:].set_visible(False)
    fig.text(.04, .072, "큰 점과 숫자는 시드 3개의 평균, 작은 점은 개별 시드입니다. 마지막 행은 전체 Hybrid와 데이터 전용 MLP를 비교합니다.", size=10.5, color=SOFT)
    fig.text(.04, .029, "위 세 행은 나머지 두 물리 항을 유지한 비교입니다. 각 행에서 출발 모델이 다르므로 세 효과를 합산할 수 없습니다.", size=10.5, color=SOFT)
    fig.savefig(folder / "effects.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main()
