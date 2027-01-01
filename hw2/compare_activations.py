"""Compare the two 63-fit sweeps with fixed seeds, masks and update counts."""
# AI use: OpenAI Codex assisted with this post-training audit and plot.
import csv
import json

import numpy as np

if __package__:
    from . import design as d
    from .figures import plt, INK, BLUE, RUST, SOFT
else:
    import design as d
    from figures import plt, INK, BLUE, RUST, SOFT

OUT = d.output_dir("silu")
STYLES = (("tanh", "Tanh", BLUE, "o"), ("silu", "SiLU", RUST, "s"))


def relative(p, h):
    return float(np.sqrt(((p - h)**2).sum() / (h**2).sum()))


def audit(folder, activation, arrays):
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    res = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    if config.pop("activation") != activation or res.get("activation", "tanh") != activation:
        raise ValueError(f"Activation differs in {folder}")
    if any(config[k] != res[k] for k in ("seed", "percent", "group", "observed_frames", "labels", "updates")):
        raise ValueError(f"Run label mismatch in {folder}")
    with np.load(folder / "prediction.npz") as z:
        p = z["frames"].astype(float)
    h = arrays["frames"]
    scores = d.score_after_fit(p, arrays)
    for key, value in scores.items():
        np.testing.assert_allclose(value, res[key], rtol=1e-6)
    if res["labels"]:
        order = arrays["train_order"][d.SEEDS.index(res["seed"])]
        ids = tuple(d.observation_ids(order, res["percent"], res["observed_frames"]).T)
        scores["train"] = relative(p[ids], h[ids])
    else:
        scores["train"] = None
    for k in ("val", "final_l2", "max_volume_error", "negative_mass", "tip_valid_fraction"):
        scores[k] = res[k]
    history = np.genfromtxt(folder / "history.csv", delimiter=",", names=True)
    for step in (2000, 3000, 4000, 5000):
        scores[f"val_{step}"] = float(history["val"][history["step"] == step].item())
    np.testing.assert_allclose(scores["val"], scores["val_5000"], rtol=1e-6)
    scores.update(d.matched_windows(p, arrays))
    for start, label in [(0, "early"), (80, "late"), (140, "future")]:
        sl = slice(start + 1, start + 61)
        scores[f"grid_{label}"] = relative(p[sl], h[sl])
    return config, scores


def paired():
    sweep = {a: {p.parent.name: p.parent for p in (d.output_dir(a) / "runs").glob("*/result.json")}
             for a in d.ACTIVATIONS}
    if sweep["silu"].keys() != sweep["tanh"].keys() or len(sweep["tanh"]) != 63:
        raise ValueError("Need the complete matched sweeps (63 runs per activation).")
    with np.load(d.OUT / "reference.npz") as z:
        arrays = {k: z[k] for k in ("train_order", "frames", "interp_idx", "train_frames",
                                      "future_frames", "query_frames")}
    h = arrays["frames"]
    print("FVM frozen at the start of each 3 s interval (%)",
          [round(100*relative(h[j], h[j+1:j+61]), 2) for j in (0, 80, 140)])
    rows = []
    for name in sorted(sweep["tanh"]):
        cfg, baseline = audit(sweep["tanh"][name], "tanh", arrays)
        cfg2, new = audit(sweep["silu"][name], "silu", arrays)
        if cfg != cfg2:
            raise ValueError(f"Unmatched experiment settings for {name}")
        row = {k: cfg[k] for k in ("group", "percent", "labels", "observed_frames", "seed", "updates")}
        for key in baseline:
            row["tanh_" + key] = baseline[key]
            row["silu_" + key] = new[key]
        for key in ("interp", "future", "query", "final_l2"):
            row["delta_" + key + "_pp"] = 100 * (new[key] - baseline[key])
        rows.append(row)
    with (OUT / "activation_pairs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def chart(rows):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True, sharey=True)
    fig.subplots_adjust(top=.812, bottom=.155, left=.094, right=.969, wspace=.1, hspace=.23)
    fig.text(.055, .939, "데이터가 줄어들 때 액막 두께 예측은 어떻게 달라질까?", size=18, weight="bold")
    fig.text(.055, .89, "선은 시드 3개의 평균, 작은 점은 각 시드의 결과입니다. 오차가 낮을수록 좋습니다.", color=SOFT)
    xs = np.array(d.FRACTIONS)
    for row, (group, label) in enumerate((("mlp", "MLP"), ("hybrid", "Hybrid"))):
        for col, (metric, title) in enumerate((("interp", "보간   0.05–7초"), ("future", "외삽   7.05–10초"))):
            ax = axes[row, col]
            ax.set_xscale("log")
            for activation, act, color, marker in STYLES:
                values = np.array([[100*r[activation+"_"+metric] for r in rows if r["group"] == group
                                    and r["observed_frames"] == 140 and r["percent"] == x] for x in xs])
                assert values.shape == (5, 3)
                ax.plot(xs, values.mean(axis=1), color=color, marker=marker, lw=2.4, ms=6, label=act)
                ax.scatter(np.repeat(xs, 3), values.ravel(), s=17, color=color, alpha=.42, linewidths=0)
            ax.set_xlim(.78, 128)
            ax.set_xticks(xs, labels=[str(x)+"%" for x in xs])
            ax.minorticks_off()
            ax.set_title(f"{label}    ·    {title}", loc="left", size=12, weight="bold", pad=9)
            ax.grid(axis="y", color="#DFE8ED")
            ax.spines[["top", "right"]].set_visible(False)
            if not col:
                ax.set_ylabel("상대 L₂ 오차 (%)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.973,.969),
               ncol=2, frameon=False)
    fig.text(.5, .067, "학습 관측점 비율   ·   1% = 560점, 10% = 5,600점, 100% = 56,000점", ha="center", color=INK)
    fig.text(.5, .025, "같은 액막 궤적 1개  /  관측 시각 140개  /  은닉층 2개 × 128  /  Adam 5,000회", ha="center", color=SOFT, size=10)
    fig.savefig(OUT / "activation_comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    pairs = paired()
    chart(pairs)
    print(f"{len(pairs)} pairs verified. Saved activation_pairs.csv and activation_comparison.png.")
