"""Inspect the original, pre-update minibatches for the five fixed-weight Hybrid fits.
Run from PDEPlayground with python -B hw2/budget_history.py. No model is trained.
OpenAI Codex assisted with implementation, numerical checks and plotting.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import ticker
from matplotlib.lines import Line2D
from figures import INK, SOFT, plt

STUDY = Path(__file__).resolve().parents[1] / "artifacts" / "hw2_005" / "study30"
OUT = STUDY / "budget_diagnostics"
COLORS = {1: "#b34521", 3: "#be8127", 10: "#008676", 30: "#3668a2", 100: "#2f3757"}
SEEDS = (17, 29, 43)
TERMS = ["data", "pde", "ic", "bc"]
GRADS = ["grad_" + k for k in TERMS]
CAPTIONS = ["Data  ·  관측", "PDE  ·  지배방정식", "IC  ·  초기조건", "BC  ·  주기 경계조건"]
PHASES = {
    "first5k": (0, 5000), "early": (0, 15000), "late": (15000, 30000),
    "last5k": (25000, 30000), "all": (0, 30000)
}


def logs():
    data = []
    for entry in json.loads((STUDY / "manifest.json").read_text(encoding="utf-8")):
        if entry["group"] != "hybrid":
            continue
        p, seed = entry["percent"], entry["seed"]
        root = Path(entry["path"])
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        expected = dict(group="hybrid", activation="tanh", percent=p, seed=seed, labels=560*p,
                        residual="strong", ic_bc=1, updates=30000, batch_size=256,
                        hidden=[128, 128], scheduler="cosine", train_end_s=7, observed_frames=140)
        assert all(cfg[k] == v for k,v in expected.items()) and "method" not in cfg, root
        frame = pd.read_csv(root / "history.csv", float_precision="round_trip")
        assert not any(col.startswith("lambda_") for col in frame)
        np.testing.assert_array_equal(frame.step, np.arange(100, 30001, 100))
        np.testing.assert_allclose(frame[TERMS].sum(axis=1), frame.loss, rtol=3e-7)
        np.testing.assert_allclose(frame.lr, .0001 + .00045*(1+np.cos(np.pi*(frame.step-1)/29999)))
        reported = frame.step.mod(500) == 0
        for column in GRADS:
            np.testing.assert_array_equal(frame[column].notna(), reported)
        for cols, mask in ((TERMS, frame.step > 0), (GRADS, reported)):
            v = frame.loc[mask, cols].to_numpy()
            assert (v > 0).all() and np.isfinite(v).all()
        data.append(frame.assign(percent=p, seed=seed))
    data = pd.concat(data, ignore_index=True).sort_values(["percent", "seed", "step"])
    expected = {(p,s) for p in COLORS for s in SEEDS}
    assert set(zip(data.percent, data.seed)) == expected
    assert len(data) == 4500 and data.grad_data.count() == 900
    return data[["percent","seed","step","loss", *TERMS,*GRADS,"lr","val","elapsed_s"]].copy()


def summary(frame, axes, cols):
    by = frame.groupby(axes, sort=False)
    assert by.size().eq(3).all() and by.seed.nunique().eq(3).all()
    result = by[cols].agg(["mean", "std"])
    result.columns = [col if stat == "mean" else col+"_sd" for col,stat in result]
    return result.reset_index()


def phases(frame):
    rows = []
    for (p,seed), run in frame.groupby(["percent","seed"]):
        for name,(start,stop) in PHASES.items():
            f = run[(run.step > start) & (run.step <= stop)]
            g = f.dropna(subset=GRADS)
            measures = {k: x for k,x in f[["loss",*TERMS,*GRADS]].median().items()}
            for term in ("pde", "ic", "bc"):
                ratio = g["grad_"+term] / g.grad_data
                measures[term+"_to_data_median"] = ratio.median()
                measures[term+"_over_data_rate"] = (ratio>1).mean()
            # These two quantities describe magnitude only. Neither is a vector sum.
            measures["data_largest_rate"] = (g.grad_data >= g[GRADS[1:]].max(axis=1)).mean()
            measures["data_share_of_norm_sum"] = (g.grad_data / g[GRADS].sum(axis=1)).median()
            rows.append(dict(percent=p,seed=seed,phase=name,n_loss=len(f),n_grad=len(g),**measures))
    return pd.DataFrame(rows)


def smooth(frame):
    # 100 updates per loss row, 500 per gradient row. Each window spans up to 2,000 updates.
    pieces = []
    for (p,seed), run in frame.groupby(["percent","seed"]):
        z = run[["percent","seed","step"]].copy()
        z[TERMS] = run[TERMS].rolling(20,min_periods=1).median()
        z[GRADS] = run[GRADS].dropna().rolling(4,min_periods=1).median()
        pieces.append(z)
    return pd.concat(pieces, ignore_index=True)


def save(frame, name):
    frame.to_csv(OUT / ("logged_" + name + ".csv"), index=False, encoding="utf-8-sig")


def plot(curves, ph, norm=False):
    title = "손실 항별 기울기 크기" if norm else "손실 항별 학습 곡선"
    ylabel = "기울기 L₂ 노름" if norm else "항별 평균제곱 오차"
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.6))
    fig.subplots_adjust(left=.087, right=.847, bottom=.176, top=.785, wspace=.68, hspace=.47)
    fig.text(.043,.915, title, fontsize=21, weight="bold", color=INK)
    fig.text(.044,.862, "고정 가중치 Hybrid   /   실제 갱신 직전 미니배치   /   시드 17, 29, 43", fontsize=11.5, color=SOFT)
    handles = [Line2D([0],[0],lw=2.6,color=c,label=f"{p}%") for p,c in COLORS.items()]
    fig.legend(handles=handles,loc="upper right",frameon=False,ncol=5,
               bbox_to_anchor=(.972,.968), columnspacing=1.55, handlelength=2.2,handletextpad=.5)
    fig.text(.961,.874,"오른쪽 표는 25,000회 이후의 시드별 중앙값 평균", ha="right", fontsize=10.5, color=SOFT)
    last = ph.loc[ph.phase=="last5k"].set_index("percent")
    for ax, k, caption in zip(axes.ravel(),GRADS if norm else TERMS,CAPTIONS):
        ax.set_title(caption, loc="left", weight="bold", size=13, pad=10)
        ax.axvspan(25,30,facecolor="#edf2f5",zorder=-3)
        ax.axvline(15,linestyle=(0,(3,3)),lw=1,color="#81969f",zorder=-2)
        for j,(p,c) in enumerate(COLORS.items()):
            z = curves.loc[curves.percent == p, ["step", k]].dropna()
            ax.plot(z.step/1000, z[k], lw=1.7, color=c, alpha=.94)
            y = .854 - .175*j
            ax.text(1.04,y, f"{p}%", transform=ax.transAxes, va="center",
                    ha="left", weight="bold", fontsize=10.5, color=c)
            val = f"{last.at[p,k]:.4f}" if norm else f"{last.at[p,k]:.6f}"
            ax.text(1.365,y, val, transform=ax.transAxes, va="center", ha="right", fontsize=10.5, color=INK)
        ax.set(xlim=(0,30),xticks=range(0,31,5),yscale="log",ylabel=ylabel)
        if norm:
            lo = curves[GRADS].min().min()
            hi = curves[GRADS].max().max()
            ax.set_ylim(min(.006, lo*.9),max(.225, hi*1.10))
            ax.set_yticks([.01,.02,.05,.1,.2],labels=["0.01","0.02","0.05","0.1","0.2"])
        else:
            ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v,pos:f"{v:.6f}".rstrip("0").rstrip(".")))
        ax.yaxis.set_minor_locator(ticker.NullLocator())
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dae4e9",lw=.75,zorder=-1)
        ax.spines[["right","top"]].set_visible(False)
        ax.tick_params(length=0,pad=5, labelsize=10)
    fig.text(.49,.105,"학습 횟수 (천 회)",ha="center",size=11)
    interval, width = (500,4) if norm else (100,20)
    fig.text(.044,.059,f"{interval}회마다 기록한 값에서 시드별로 직전 최대 {width}개의 중앙값을 구한 뒤 세 시드의 평균을 그렸습니다. 점선은 15,000회, 음영은 마지막 5,000회입니다.",size=10.4,color=SOFT)
    note = "세로축은 공통 로그 눈금입니다. 물리 항의 개별 노름만으로 합산 기울기의 방향과 크기를 정할 수 없습니다." if norm else "세로축은 패널별 로그 눈금입니다. PDE와 BC는 학습에 사용한 무차원 척도를 반영합니다."
    fig.text(.044,.022,note,size=10,color=SOFT)
    fig.text(.96,.022,"분석·그래프 지원  ·  OpenAI Codex",ha="right",size=9.5,color=SOFT)
    fig.savefig(OUT / ("logged_norms.png" if norm else "logged_losses.png"),dpi=150,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    raw = logs()
    save(raw,"raw")
    save(summary(raw,["percent","step"],["loss", *TERMS,*GRADS,"val","lr","elapsed_s"]),"summary")
    ph = phases(raw)
    ps = summary(ph,["percent","phase"],list(ph)[5:])
    save(ph,"phases")
    save(ps,"phase_summary")
    curves = smooth(raw)
    points = summary(curves,["percent","step"],TERMS+GRADS)
    save(curves,"smooth_by_seed")
    save(points,"smooth_summary")
    plot(points,ps)
    plot(points,ps,norm=True)
    print(ps.loc[ps.phase=="late",["percent",*GRADS,"pde_to_data_median","data_largest_rate","data_share_of_norm_sum"]].to_string(index=False))
