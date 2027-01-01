"""Plot PDE-weight gradient competition and losses without importing torch.

AI use: OpenAI Codex assisted with figures. Rebuild with
python hw2/weight_grad_plots.py after weight_grads.py.
"""
import os
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import pandas as pd
import numpy as np
from matplotlib.lines import Line2D
from figures import OUT as ROOT, plt, INK, SOFT

OUT = ROOT / "study30" / "weights"
FORMS = {"strong": ("Strong", "#096482"), "box": ("Integral", "#BE4726")}
COLORS = {0.: "#788795", .1: "#008770", .25: "#1465B0", .5: "#814798", 1.: "#CF501D"}
KEYS = ["residual", "pde_weight", "active", "seed"]


def grid(n, title, subtitle, handles, foot):
    fig, axes = plt.subplots(2, n, figsize=(15.4 if n == 4 else 13.6, 8))
    fig.subplots_adjust(left=.068, bottom=.14, right=.975, top=.80, wspace=.34, hspace=.50)
    fig.text(.04, .945, title, fontsize=18, weight="bold")
    fig.text(.04, .900, subtitle, fontsize=11, color=SOFT)
    fig.legend(handles=handles, loc="upper right", ncol=len(handles),
               bbox_to_anchor=(.985, .989), frameon=False, columnspacing=1.15, handlelength=2)
    fig.text(.04, .048, foot, fontsize=10.5, color=SOFT)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#E2E9EE", lw=.8)
        ax.tick_params(labelsize=10)
    return fig, axes


def save(fig, name):
    fig.savefig(OUT / f"grad_{name}.png", dpi=175, facecolor="white")
    plt.close(fig)


def summary(phases, magnitude=False):
    late = phases[phases.phase == "late"]
    if magnitude:
        title = "고정 평가와 훈련 기록의 기울기 비교"
        fields = [("median_ratio", "가중 전 비율 · 고정점"),
                  ("logged_ratio", "가중 전 비율 · 훈련 배치"),
                  ("weighted_ratio", "가중 후 비율 · 고정점"),
                  ("logged_weighted_ratio", "가중 후 비율 · 훈련 배치"),
                  ("median_cos", "cos(Data, PDE)"),
                  ("cos_data_cond", "cos(Data, IC+BC)"),
                  ("cos_data_physics", "cos(Data, 물리항 합)"),
                  ("cos_data_total", "cos(Data, 전체)")]
        foot = "비율은 PDE와 Data의 기울기 노름비입니다. 코사인은 고정점에서 계산했습니다. λ=0의 빈 기호는 사후 평가입니다. 가중 전 비율은 로그 척도이며 λ=0의 훈련 배치에는 PDE가 없습니다."
    else:
        title = "PDE가 데이터 기울기를 얼마나 상쇄하는가"
        fields = [("negative_rate", "Data–PDE 음의 코사인 (%)"),
                  ("weighted_ratio", "가중 PDE / Data 기울기 크기"),
                  ("pde_projection", "Data 방향의 가중 PDE 성분"),
                  ("physics_against_data", "Data–물리항 합 음의 코사인 (%)"),
                  ("total_against_data", "Data–전체 음의 코사인 (%)"),
                  ("pde_flips_total", "PDE를 더하면 방향이 뒤집힌 비율 (%)")]
        foot = "λ=0의 빈 기호는 학습에 쓰이지 않은 PDE의 사후 평가입니다. 우측 아래는 같은 파라미터에서 Data+IC+BC에 PDE를 더해 Data 방향 성분이 양에서 음으로 바뀐 비율입니다."
    handles = [Line2D([], [], label=title, color=color, marker="o" if k == "strong" else "s",
                      ls="-" if k == "strong" else "--", lw=2)
               for k, (title, color) in FORMS.items()]
    fig, axes = grid(len(fields)//2, title,
                     "15,500~30,000 step의 평가 30회   ·   비율 또는 중앙값을 시드별로 계산   ·   점과 막대는 세 시드 평균 ± 표본 SD",
                     handles, foot)
    for ax, (key, title) in zip(axes.flat, fields):
        percent = title.endswith("(%)")
        scale = 100 if percent else 1
        ax.set_title(title, loc="left", fontsize=12.5, weight="bold", pad=10)
        if key.endswith("ratio") or key == "pde_projection":
            ax.axhline(-1 if key == "pde_projection" else 1, color="#82919C", ls=":", lw=1.2)
        if key in ("median_ratio", "logged_ratio"):
            ax.set_yscale("log")
        else:
            ax.axhline(0, color="#94A5B3", lw=.8)
        if magnitude and ax in axes[1]:
            ax.set_ylim(-1.05, 1.05)
        for i, (kind, (_, color)) in enumerate(FORMS.items()):
            series = late.loc[late.residual == kind].groupby("pde_weight")[key]
            x = np.arange(series.ngroups) + (i - .5) * .105
            y, sd = scale * series.mean().to_numpy(), scale * series.std().to_numpy()
            inactive = int(key in ("negative_rate", "median_ratio", "median_cos"))
            if inactive:
                ax.plot(x[:2], y[:2], color=color, ls=":", lw=1)
            ax.plot(x[inactive:], y[inactive:], color=color, lw=1.9, ls="--" if i else "-")
            for j, (xx, yy, err) in enumerate(zip(x, y, sd)):
                if key == "logged_ratio" and not j:
                    assert np.isnan(yy)
                    continue
                ax.errorbar(xx, yy, err, color=color, marker="o" if i == 0 else "s",
                            mec=color, mfc="white" if j < inactive else color, capsize=3,
                            markersize=6, lw=1.25)
        ax.set_xticks(range(len(COLORS)), [f"{w:g}" for w in COLORS])
        ax.set_xlim(-.35, len(COLORS)-.65)
        if ax in axes[1]:
            ax.set_xlabel("PDE 가중치 λ")
        if percent:
            bottom, top = ax.get_ylim()
            ax.set_ylim(min(-3, bottom), max(10, top))
    if magnitude:
        raw = late.groupby(["residual", "pde_weight"])[["median_ratio", "logged_ratio"]]
        lo, hi = (raw.mean() - raw.std()).min().min(), (raw.mean() + raw.std()).max().max()
        assert lo > 0
        for ax in axes[0, :2]:
            ax.set_ylim(lo*.8, hi*1.25)
        a, b = axes[0, 2:]
        limits = [a.get_ylim(), b.get_ylim()]
        for ax in (a, b):
            ax.set_ylim(min(x[0] for x in limits), max(x[1] for x in limits))
    save(fig, "magnitude" if magnitude else "conflict")


def curves(data, category):
    handles = [Line2D([], [], color=c, lw=2, label=f"λ={w:g}", ls="--" if not w else "-")
               for w, c in COLORS.items()]
    fixed = category != "logged"
    # Non-overlapping bins ending at the labeled steps. No interpolation of individual seed logs.
    width = 2500 if fixed else 1000
    data = data.assign(k=((data.step - 1) // width + 1) * width / 1000)
    if category == "curves":
        title = "기울기 크기와 방향의 변화"
        fields = [("weighted_ratio", "가중 PDE / Data"),
                  ("cos_data_pde", "cos(Data, PDE)"),
                  ("pde_projection", "PDE의 Data 방향 성분"),
                  ("cos_data_total", "cos(Data, 전체)")]
        foot = "방향 성분은 λ(D·P)/‖D‖²입니다. −1이면 PDE가 데이터 기울기의 평행 성분을 상쇄합니다. λ=0에서 cos(Data, PDE)는 사후 진단입니다. 전체 기울기는 Adam 업데이트와 다릅니다."
    elif category == "norms":
        title = "손실별 기울기 노름"
        fields = [("g_data", "Data"), ("g_ic", "IC"), ("g_bc", "BC"), ("g_pde", "PDE")]
        foot = "가중치를 곱하기 전 파라미터 기울기의 L2 노름입니다. λ=0의 PDE 기울기는 사후 진단입니다. 세로축은 로그 척도이며 각 열의 범위가 다릅니다."
    else:
        title = "고정 평가점의 손실 변화" if fixed else "훈련 중 기록한 손실 변화"
        fields = [("data", "Data"), ("ic", "IC"), ("bc", "BC"), ("pde", "PDE")]
        foot = ("데이터는 5,600점 전체, IC는 모든 격자점, BC는 1,024쌍의 고정 표본을 썼습니다. λ=0의 PDE 손실은 사후 진단입니다. 원래 손실을 로그 척도로 표시했습니다."
                if fixed else "매 업데이트 직전의 표본에서 100 step마다 기록한 가중치 적용 전 손실입니다. λ=0에는 PDE 학습 로그가 없습니다. 세로축은 로그 척도입니다.")
    subtitle = ("업데이트 후 고정 평가 5회씩 묶은 2,500 step 구간" if fixed
                else "훈련 중 기록 10회씩 묶은 1,000 step 구간")
    fig, axes = grid(4, title, subtitle + "   ·   각 구간의 시드별 중앙값을 세 시드에 걸쳐 평균   ·   가로축은 구간 끝 (천 step)", handles, foot)
    keys = [key for key, _ in fields]
    binned = data.groupby(KEYS + ["k"])[keys].median().reset_index()
    means = binned.groupby(["residual", "pde_weight", "k"])[keys].mean()
    for i, (kind, (label, color)) in enumerate(FORMS.items()):
        for j, (key, title) in enumerate(fields):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(title, loc="left", weight="bold", fontsize=12.5, pad=10)
            if j == 0:
                ax.set_ylabel(label, color=color, weight="bold", labelpad=8)
            if category != "curves":
                ax.set_yscale("log")
            else:
                ax.axhline(0, color="#94A5B3", lw=1)
                if key == "pde_projection":
                    ax.axhline(-1, color="#82919C", ls=":", lw=1)
                elif key == "weighted_ratio":
                    ax.axhline(1, color="#82919C", ls=":", lw=1)
                else:
                    ax.set_ylim(-1.05, 1.05)
            for w, shade in COLORS.items():
                f = means.loc[(kind, w), key].dropna()
                ax.plot(f.index, f, color=shade, lw=1.85, ls="--" if not w else "-")
            ax.set_xlim(0, 30.5)
            ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
    for a, b in axes.T:
        limits = [a.get_ylim(), b.get_ylim()]
        for ax in (a, b):
            ax.set_ylim(min(x[0] for x in limits), max(x[1] for x in limits))
    save(fig, category)


def main():
    phases = pd.read_csv(OUT / "grad_phases_by_seed.csv")
    fixed = pd.read_csv(OUT / "grad_fixed_by_seed.csv")
    logged = pd.read_csv(OUT / "grad_logged_by_seed.csv")
    for df, n in [(phases, 4), (fixed, 60), (logged, 300)]:
        groups = df.groupby(KEYS)
        assert groups.ngroups == 30 and groups.size().eq(n).all()
    summary(phases)
    summary(phases, magnitude=True)
    for key in ("curves", "losses", "norms"):
        curves(fixed, key)
    curves(logged, "logged")


if __name__ == "__main__":
    main()
