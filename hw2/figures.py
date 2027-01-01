"""HW2 visuals. No arguments plots sampling, CSV plots results, --run DIR plots a fit."""
# AI use: OpenAI Codex assisted with the diagnostic figures.
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

if __package__:
    from .design import (OUT, FRACTIONS, SHOTS, SHOT_BUDGET, TRAIN_FRAMES,
                         OBS_PER_FRAME, DEFAULT_ACTIVATION, output_dir)
else:
    from design import (OUT, FRACTIONS, SHOTS, SHOT_BUDGET, TRAIN_FRAMES,
                        OBS_PER_FRAME, DEFAULT_ACTIVATION, output_dir)


INK, BLUE, RUST, SOFT = "#132e45", "#106B89", "#C6461C", "#587086"
ACTIVATIONS = {"silu": "SiLU", "tanh": "Tanh"}
available = {f.name for f in font_manager.fontManager.ttflist}
fonts = ["DejaVu Sans", "Malgun Gothic", "AppleGothic", "Noto Sans CJK KR"]
plt.rcParams.update({"font.family": [name for name in fonts if name in available],
                     "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#C9D5DF",
                     "xtick.color": SOFT, "ytick.color": SOFT, "font.size": 11})


def _activation(path, requested, records):
    """Cross-check supplied activation, run metadata and activation-specific folders."""
    keys = {row["activation"].lower() for row in records if row.get("activation")}
    path = Path(path).resolve()
    if OUT.resolve() in path.parents:
        parts = path.relative_to(OUT.resolve()).parts
        if parts[0] in ("part_a_30k", "loss_audit") and len(parts) > 1:
            if parts[1] in ACTIVATIONS:
                keys.add(parts[1])
        elif parts[0] in ACTIVATIONS:
            keys.add(parts[0])
        elif parts[0] in ("runs", "metrics.csv"):
            keys.add("tanh")  # The original 5,000-step runs predate the SiLU subfolder.
    if requested:
        keys.add(requested)
    if len(keys) > 1 or not keys.issubset(ACTIVATIONS):
        raise ValueError(f"Activation mismatch for {path}: {sorted(keys)}")
    return keys.pop() if keys else DEFAULT_ACTIVATION


def design_plot(activation=DEFAULT_ACTIVATION):
    destination = output_dir(activation)
    destination.mkdir(exist_ok=True, parents=True)
    with np.load(OUT / "reference.npz") as data:
        seconds = data["times_s"]
        k = np.flatnonzero(np.isclose(seconds, 2.5))[0]
        axis = 100 * data["L"] * data["axis"]
        order = data["train_order"][0, np.flatnonzero(data["train_frames"] == k)[0], :OBS_PER_FRAME]
        wet = data["frames"][k] >= data["threshold"]
        start, stop = seconds[data["future_frames"][[0, -1]]]
        seed = data["seeds"][0]
    fig = plt.figure(figsize=(12, 8.3))
    fig.text(.055, .937, "A     관측 시각을 고정하고 매번 측정하는 점 수를 줄입니다", size=17, weight="bold")
    fig.text(.055, .892, f"{ACTIVATIONS[activation]} 실험  ·  {len(TRAIN_FRAMES)}개 시각 중 2.5초의 예시  ·  시드 {seed}  ·  연한 영역은 FVM 두께가 0.08 mm 이상인 곳입니다.", color=SOFT)
    for i, pct in enumerate((1, 10, 100)):
        idx = order[:len(order) * pct // 100]
        y, x = np.unravel_index(idx, wet.shape)
        hit = wet[y, x]
        ax = fig.add_axes([.092 + .311 * i, .505, .195, .282])
        ax.contourf(axis, axis, wet.astype(float), levels=[.5, 1.5], colors=["#D0F0EB"])
        ax.contour(axis, axis, wet.astype(float), levels=[.5], colors=["#338C86"], linewidths=1.2)
        for mask, color in ((~hit, "#738EA4"), (hit, RUST)):
            ax.scatter(axis[x[mask]], axis[y[mask]], s=(35, 16, 5)[i], c=color, ec="none")
        ax.set(xlim=(0, 20), ylim=(0, 20), xticks=[0, 10, 20], yticks=[0, 10, 20], aspect="equal")
        ax.tick_params(labelsize=9, length=2)
        if i == 0:
            ax.set_ylabel("y (cm)")
        ax.set_title(f"{pct}%   ·   {len(idx):,}개 관측", size=13, weight="bold", pad=11)
        ax.text(.5, -.17, f"0.08 mm 이상  {hit.sum()}개", transform=ax.transAxes,
                ha="center", color=RUST, weight="bold")
        ax.text(1.04, -.02, "x (cm)", transform=ax.transAxes, size=9, color=SOFT)
    fig.text(.055, .365, "B     총 1,680개 관측점을 서로 다른 수의 시각에 나눠 배치합니다", size=17, weight="bold")
    ax = fig.add_axes([.185, .106, .759, .215])
    ax.axvspan(7, 10, color="#FDE8DB")
    ax.axvline(7, color=RUST, ls="--", lw=1)
    for y, (n, frames) in enumerate(SHOTS.items()):
        ax.plot([0, 7], [y, y], lw=1, color="#C9D5DF")
        ax.scatter(seconds[list(frames)], [y] * n, c=BLUE, s=min(52, 8000 / n**1.5), zorder=3)
    ax.set_yticks(range(len(SHOTS)), [f"{n}회 × {SHOT_BUDGET // n:,}점" for n in SHOTS])
    ax.set(xlim=(0, 10), ylim=(len(SHOTS) - .45, -.55), xticks=range(11), xlabel="시간 (초)")
    ax.tick_params(axis="y", length=0, pad=12)
    for side in ("top", "left", "right"):
        ax.spines[side].set_visible(False)
    ax.text(8.5, (len(SHOTS)-1)/2, f"외삽 평가\n{start:g}–{stop:g}초", ha="center", va="center", color=RUST, weight="bold")
    fig.savefig(destination / "sampling.png", dpi=150)
    plt.close(fig)


def accuracy_plot(path, activation=None):
    """Plot only completed runs. A missing case is never filled with a synthetic value."""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    activation = _activation(path, activation, rows)
    scores = {}
    for row in rows:
        group = row["group"]
        if group not in ("mlp", "hybrid", "physics", "conditions", "box"):
            continue
        if not all(row.get(k) for k in ("interp", "future")):
            continue
        key = (group, int(row["percent"]), int(row["observed_frames"]))
        seed = int(row["seed"])
        values = scores.setdefault(key, {})
        v = np.array([float(row["interp"]), float(row["future"]), float(row.get("query") or "nan")])
        if seed in values or not np.isfinite(v[:2]).all() or (v < 0).any():
            raise ValueError(f"Duplicate or invalid result: {key}")
        values[seed] = v * 100
    if not scores:
        raise ValueError("No completed runs with interpolation and extrapolation errors")
    n = len(TRAIN_FRAMES)
    panels = []
    if any(k[2] == n or k[0] == "physics" for k in scores):
        panels.append(False)
    if any(k[1] == 3 and 0 < k[2] < n for k in scores):
        panels.append(True)
    if not panels:
        raise ValueError("No runs match the reference design")
    figure_height = 4.1*len(panels)+1.0
    fig, axes = plt.subplots(len(panels), 2, figsize=(11.6, figure_height), squeeze=False)
    fig.subplots_adjust(left=.075, right=.98, top=1-1.34/figure_height,
                        bottom=.68/figure_height, hspace=.52, wspace=.23)
    handles = {}
    for few, panel in zip(panels, axes):
        xs = list(SHOTS) if few else list(FRACTIONS)
        for ax, metric in zip(panel, [2 if few else 0, 1]):
            for group, label, color, marker in (("mlp", "MLP", BLUE, "o"),
                                                ("hybrid", "Data + physics", RUST, "D"),
                                                ("conditions", "10% + IC/BC", "#6C47A3", "s"),
                                                ("box", "10% + integral PDE", "#047D59", "^")):
                if few and group in ("conditions", "box"):
                    continue
                points = []
                for x in xs:
                    key = (group, 3 if few else x, x if few else n)
                    vals = [v[metric] for v in scores.get(key, {}).values() if np.isfinite(v[metric])]
                    if vals:
                        points.append((x, np.mean(vals), np.std(vals, ddof=1) if len(vals)>1 else 0))
                if points:
                    x, mean, sd = np.array(points).T
                    ax.errorbar(x, mean, yerr=sd, fmt=marker+"-", c=color, label=label, capsize=4)
            baseline = [v[metric] for v in scores.get(("physics", 0, 0), {}).values() if np.isfinite(v[metric])]
            if baseline:
                ax.axhline(np.mean(baseline), color=SOFT, ls="--", label="Physics only")
            ax.set_xscale("log")
            ax.set_xlim(min(xs)*.85, max(xs)*1.18)
            ax.set_xticks(xs, labels=[str(x) for x in xs])
            ax.minorticks_off()
            ax.set_xlabel(f"관측 시각 수 (총 {SHOT_BUDGET:,}점)" if few else "관측점 예산 (%)")
            ax.set_ylabel("상대 L₂ 오차 (%)")
            ax.set_title(("보간", "외삽 · 7초 이후", "공통 시각의 시험점")[metric], weight="bold", loc="left")
            ax.grid(axis="y", alpha=.22)
            if ax.has_data():
                marks, labels = ax.get_legend_handles_labels()
                handles.update(zip(labels, marks))
            else:
                ax.text(.5,.5,"공통 시각 지표 미기록", transform=ax.transAxes, ha="center")
    counts = [len(v) for v in scores.values()]
    seeds = str(min(counts)) if min(counts) == max(counts) else f"{min(counts)}–{max(counts)}"
    title = f"{ACTIVATIONS[activation]}   ·   완료한 학습 {sum(counts)}회   ·   조건별 시드 {seeds}개"
    if max(counts) > 1:
        title += "   ·   평균과 표본 표준편차"
    fig.suptitle(title, weight="bold", y=1-.12/figure_height)
    fig.legend(list(handles.values()), list(handles), ncol=len(handles), frameon=False,
               loc="upper center", bbox_to_anchor=(.5, 1-.43/figure_height), fontsize=10)
    fig.savefig(Path(path).with_suffix(".png"), dpi=150)
    plt.close(fig)


def _read_series(path):
    """Plain numeric values, empty diagnostics and invalid fronts become gaps."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No records in {path}")
    def column(key):
        return np.array([float(row[key] or "nan") for row in rows])
    return column


def _time_axis(ax, t):
    ax.axvspan(7, t[-1], color="#FDE8DB", alpha=.75, lw=0)
    ax.axvline(7, color=RUST, lw=1, ls="--")
    ax.set(xlim=(0, t[-1]), xlabel="시뮬레이션 시간 (초)", xticks=(0, 2, 4, 6, 7, 8, 10))


def run_plot(run_dir, activation=None):
    """Plot the saved trajectory and its fit diagnostics, retaining raw signed heights."""
    run_dir = Path(run_dir)
    title = run_dir.name
    config = {}
    if (run_dir / "config.json").exists():
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8-sig"))
        labels = {"mlp":"MLP", "physics":"Physics only", "conditions":"Data + IC/BC",
                  "hybrid":"Data + physics", "box":"Data + physics (integral)"}
        if {"group","percent","observed_frames","seed"} <= config.keys():
            title = labels.get(config["group"], config["group"])
            if config["observed_frames"]:
                title += f'   ·   관측점 {config["percent"]}%   ·   {config["observed_frames"]}개 시각'
            title += f'   ·   시드 {config["seed"]}'
    activation = _activation(run_dir, activation, [config])
    title = f"{ACTIVATIONS[activation]}  {title}"
    history = _read_series(run_dir / "history.csv")
    diag = _read_series(run_dir / "diagnostics.csv")
    step, seconds = history("step"), diag("time_s")
    with np.load(OUT / "reference.npz") as data, np.load(run_dir / "prediction.npz") as model:
        if seconds.shape != data["times_s"].shape or not np.allclose(seconds, data["times_s"]):
            raise ValueError("Time axis differs from the HW2 reference")
        ids = [np.flatnonzero(np.isclose(seconds, s))[0] for s in (7, 10)]
        height_mm = float(data["H"]) * 1000
        width_cm = float(data["L"]) * 100
        ref, pred = data["frames"], model["frames"]
        if ref.shape != pred.shape or not np.isfinite(pred).all():
            raise ValueError("Nonfinite or incorrectly shaped prediction")
        ref, pred = ref[ids] * height_mm, pred[ids] * height_mm

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6), layout="constrained")
    losses, validation, relative, tip, volume, negative = axes.flat
    for ax in axes.flat:
        ax.grid(axis="y", color="#DCE6EC", lw=.7)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.tick_params(labelsize=9)
    for ax in (relative, tip, volume, negative):
        _time_axis(ax, seconds)
    terms = (("data", "데이터", BLUE), ("ic", "초기", "#4F8C56"), ("bc", "경계", "#8056A1"),
             ("pde", "PDE", RUST), ("loss", "전체", INK))
    for key, label, color in terms:
        vals = history(key)
        if (vals > 0).any() and not (key == "data" and np.allclose(vals, history("loss"))):
            losses.plot(step, np.where(vals > 0, vals, np.nan), lw=1.6, c=color, label=label)
    losses.set(yscale="log", xlabel="가중치 갱신 횟수", ylabel="손실 (로그)")
    if len(losses.lines) > 1:
        lo, hi = losses.get_ylim()
        losses.set_ylim(top=hi * (hi/lo)**.18)
        losses.legend(loc="upper center", ncol=5, fontsize=8, columnspacing=.8, handlelength=1.1, frameon=False)
    val = history("val")
    keep = np.isfinite(val)
    validation.plot(step[keep], 100 * val[keep], color=BLUE, marker=".", markersize=4)
    validation.set(xlabel="가중치 갱신 횟수", ylabel="상대 L₂ 오차 (%)")
    relative.plot(seconds, 100 * diag("rel_l2"), color=BLUE, lw=2)
    relative.set_ylabel("상대 L₂ 오차 (%)")
    tip.plot(seconds, diag("front_true_mm"), color=INK, lw=2, label="FVM")
    front = diag("front_pred_mm")
    valid = np.isfinite(front).sum()
    tip.plot(seconds, front, color=RUST, lw=1.8, marker=".", markersize=2,
             label=f"예측 유효 {valid}/{len(front)}회")
    tip.set_ylabel("오른쪽 전선 위치 (mm)")
    tip.legend(fontsize=9, frameon=False)
    volume.plot(seconds, 100 * diag("volume_error"), color=BLUE, lw=2)
    volume.set_ylabel("초기 체적 대비 오차 (%)")
    negative.plot(seconds, 100 * diag("negative_fraction"), color=RUST, lw=2)
    negative.set_ylabel("음수 셀 비율 (%)")
    for ax, label in zip(axes.flat, ("학습 손실", "검증 오차", "전 영역의 두께장 오차", "전선 추적", "체적 보존", "두께가 음수인 영역")):
        ax.set_title(label, weight="bold", fontsize=13, loc="left", pad=10)
    fig.suptitle(f"{title}     ·     주황색 영역은 7초 이후 외삽 구간입니다", weight="bold", fontsize=14)
    fig.savefig(run_dir / "diagnostics.png", dpi=145)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), layout="constrained")
    diff = pred - ref
    low, high = min(0, pred.min()), max(ref.max(), pred.max())
    bound = max(abs(diff).max(), 1e-12)
    xy = (0, width_cm, 0, width_cm)
    for j, (name, values) in enumerate((("FVM", ref), ("신경망 예측", pred), ("예측 − FVM", diff))):
        axes[0, j].set_title(name, color=INK, fontsize=13, weight="bold", pad=10)
        for i, ax in enumerate(axes[:, j]):
            limits = dict(cmap="RdBu_r", vmin=-bound, vmax=bound) if j == 2 else dict(cmap="viridis", vmin=low, vmax=high)
            image = ax.imshow(values[i], origin="lower", extent=xy, interpolation="none", **limits)
            ax.set(xticks=[0, 10, 20], yticks=[0, 10, 20])
            if j == 0:
                ax.set_ylabel(f"{seconds[ids[i]]:g}초    ·    y (cm)")
            if i == 1:
                ax.set_xlabel("x (cm)")
        if j:
            cbar = fig.colorbar(image, ax=axes[:, :2] if j == 1 else axes[:, 2], shrink=.83, pad=.04)
            cbar.set_label("두께 차이 (mm)" if j == 2 else "두께 (mm)")
    fig.suptitle(f"{title}     ·     학습 구간의 끝과 3초 뒤의 액막", weight="bold", fontsize=14)
    fig.savefig(run_dir / "fields.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="?", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--activation", choices=tuple(ACTIVATIONS),
                        help=f"Default: {ACTIVATIONS[DEFAULT_ACTIVATION]}. Explicit paths infer their activation.")
    args = parser.parse_args()
    if args.run:
        run_plot(args.run, args.activation)
    if args.metrics:
        accuracy_plot(args.metrics, args.activation)
    if not (args.run or args.metrics):
        design_plot(args.activation or DEFAULT_ACTIVATION)
