"""Plot the full-set data-only MLP convergence curves, using all paired seeds."""
# AI use: OpenAI Codex assisted with the comparison and plotting.
import csv
import json
import numpy as np

if __package__:
    from . import design as d
    from .figures import plt, BLUE, RUST, SOFT, INK
else:
    import design as d
    from figures import plt, BLUE, RUST, SOFT, INK

OUT = d.OUT / "part_a_30k"
STEPS = np.arange(0, 30001, 100)
SERIES = [("tanh", "Tanh", BLUE), ("silu", "SiLU", RUST)]
METRICS = ("train_rel_l2", "val", "train_mse", "val_mse")


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def load_curves():
    history, by_step, per_run, stats = [], [], [], {}
    for activation, label, _ in SERIES:
        series = []
        for seed in d.SEEDS:
            folder = OUT / activation / "runs" / f"mlp_p100_t140_s{seed}"
            result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            assert result["activation"] == activation and result["seed"] == seed
            assert result["updates"] == 30000 and result["labels"] == 56000
            assert result["group"] == "mlp" and not result["ic_bc"] and result["residual"] == "none"
            log = np.genfromtxt(folder / "history.csv", names=True, delimiter=",")
            np.testing.assert_array_equal(log["step"], STEPS)
            for metric in METRICS:
                assert np.isfinite(log[metric]).all()
                np.testing.assert_allclose(log[metric][-1], result[metric])
            series.append(log)
            for i, step in enumerate(STEPS):
                history.append(dict(activation=label, seed=seed, step=step, lr=log["lr"][i],
                                    **{key:log[key][i] for key in METRICS}))
            j = log["val"].argmin()
            per_run.append(dict(activation=label, seed=seed, train_pct=100*log["train_rel_l2"][-1],
                                val_pct=100*log["val"][-1], min_val_pct=100*log["val"][j],
                                min_val_step=STEPS[j], val_drop_last_5000_pp=100*(log["val"][-51]-log["val"][-1])))
        stats[activation] = {}
        data = np.stack(series)
        for metric in METRICS:
            m = data[metric] * (1 if "mse" in metric else 100)
            stats[activation][metric] = m.mean(0), m.std(0, ddof=1)
        for j, step in enumerate(STEPS):
            row = dict(activation=label, step=step)
            for key, (avg, sd) in stats[activation].items():
                stem = {"train_rel_l2":"train_pct", "val":"val_pct"}.get(key, key)
                row[stem], row[stem+"_sd"] = avg[j], sd[j]
            row["gap_pp"] = row["val_pct"] - row["train_pct"]
            by_step.append(row)
            if step % 5000 == 0:
                print(label, step, *(round(row[k], 3) for k in ("train_pct","train_pct_sd","val_pct","val_pct_sd","gap_pp")))
    save("history_all.csv", history)
    save("curves.csv", by_step)
    save("final_by_seed.csv", per_run)
    return stats


def draw(stats):
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.8), gridspec_kw={"height_ratios":[1.35,1]})
    fig.subplots_adjust(left=.085, right=.966, top=.806, bottom=.13, hspace=.44, wspace=.18)
    fig.text(.045,.931,"Part A   |   데이터 100%에서 MLP의 학습·검증 오차", weight="bold", size=19)
    fig.text(.045,.878,"은닉층 128 × 128   ·   Adam 30,000회   ·   100회마다 전체 표본에서 측정   ·   선은 시드 3개의 평균, 음영은 ±1 표준편차", color=SOFT, size=11)
    windows = []
    for first in (0, 200):
        lo, hi = [], []
        for s in stats.values():
            for metric in ("train_rel_l2", "val"):
                avg, sd = s[metric]
                lo.append(np.min((avg-sd)[first:]))
                hi.append(np.max((avg+sd)[first:]))
        windows.append((5*np.floor((min(lo)-1)/5),5*np.ceil((max(hi)+1)/5)))
    for col, (metric, heading) in enumerate([("train_rel_l2","Training   ·   학습점 56,000개"),("val","Validation   ·   검증점 140,000개")]):
        for row, first in enumerate([0,200]):
            ax = axes[row,col]
            x = STEPS[first:]/1000
            for activation, name, color in SERIES:
                mu, sd = [v[first:] for v in stats[activation][metric]]
                ax.fill_between(x,mu-sd,mu+sd,color=color,alpha=.15,linewidth=0)
                ax.plot(x,mu,color=color,linewidth=2.15 if row==0 else 1.9,label=name)
                ax.scatter(30,mu[-1],s=40,color=color,zorder=5,clip_on=False)
                if row:
                    ax.annotate(f"{mu[-1]:.2f}%", (30,mu[-1]), xytext=(9,0), textcoords="offset points",
                                va="center",color=color,weight="bold",size=11)
            if not row:
                ax.set_title(heading, loc="left", pad=10, color=INK, weight="bold", size=13)
                ax.set_xticks(np.arange(0,31,5))
                ax.axvline(5, color=SOFT, lw=.95, ls="--", zorder=0)
                ax.set(xlim=(0,30), ylim=(0,windows[0][1]))
                ax.axvspan(20,30,color=SOFT,alpha=.05,lw=0)
            else:
                ax.set_title("마지막 10,000회 확대", loc="left", size=11.5, pad=8, weight="bold")
                ax.set(xticks=np.arange(20,31,2),xlim=(20,32),ylim=windows[1])
                ax.set_xlabel("학습 횟수 (천 회)", size=10)
            if col==0:
                ax.set_ylabel("상대 L₂ 오차 (%)")
            ax.grid(axis="y", color="#dfe8ed",linewidth=.75)
            ax.set_axisbelow(True)
            ax.tick_params(length=0,pad=6)
            ax.spines[["right","top"]].set_visible(False)
    fig.legend(*axes[0,0].get_legend_handles_labels(), ncol=2, frameon=False, loc="upper right",
               bbox_to_anchor=(.969,.97),fontsize=12)
    fig.text(.047,.028,"세로 점선은 5,000회입니다. 두 모델 모두 처음부터 학습률을 30,000회에 걸쳐 0.001에서 0.0001까지 낮췄습니다.", size=10, color=SOFT)
    fig.savefig(OUT/"convergence.png",dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    draw(load_curves())
