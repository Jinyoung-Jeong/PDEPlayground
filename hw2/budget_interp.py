"""Explain the paired Hybrid-MLP interpolation error gap on held-out points only.
OpenAI Codex assisted with code, numerical verification, and plotting.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import design as d

B = d.OUT / "study30"
OUT = B / "budget_diagnostics"
GROUPS = ("mlp", "hybrid")
REGIONS = ("front", "wet_interior", "dry_exterior")


def analyze():
    items = json.loads((B / "manifest.json").read_text(encoding="utf-8"))
    paths = {(x["group"], x["percent"], x["seed"]): Path(x["path"])
             for x in items if x["group"] in GROUPS}
    assert len(paths) == 30
    with np.load(d.OUT / "reference.npz") as f:
        h = f["frames"][d.TRAIN_FRAMES].astype(float)
        idx = f["interp_idx"]
    assert idx.shape == (140, 1000)
    samp = (np.arange(len(h))[:, None], *np.divmod(idx, h.shape[-1]))
    true = h[samp]
    den = np.square(true).sum()
    # Same 3x3 periodic neighbourhood as c30measure.masks. Only the region
    # classification uses the full grid, all reported errors use test indices.
    wet = h >= d.WET
    bits = [np.roll(wet, (j, i), axis=(-2,-1)) for j in (-1,0,1) for i in (-1,0,1)]
    front = np.logical_or.reduce(bits) & ~np.logical_and.reduce(bits)
    masks = {"front": front[samp], "wet_interior": (wet & ~front)[samp],
             "dry_exterior": (~wet & ~front)[samp]}
    assert np.all(sum(masks.values()) == 1)
    rows = []
    for p in d.FRACTIONS:
        for seed in d.SEEDS:
            entry = dict(percent=p, seed=seed)
            sse = {}
            for name, m in masks.items():
                entry[name+"_share_pct"] = 100*m.mean()
            for g in GROUPS:
                path = paths[g, p, seed]
                run = json.loads((path / "result.json").read_text(encoding="utf-8"))
                assert run["updates"] == 30000 and run["activation"] == "tanh"
                assert (run["group"], run["percent"], run["seed"]) == (g, p, seed)
                with np.load(path / "prediction.npz") as a:
                    pred = a["frames"][d.TRAIN_FRAMES][samp].astype(float)
                err = np.square(pred-true)
                rel = np.sqrt(err.sum()/den)
                np.testing.assert_allclose(rel, run["interp"], rtol=1e-7)
                entry[g+"_pct"] = 100*rel
                wet_mask = masks["wet_interior"]
                entry[g+"_wet_interior_bias_mm"] = d.gc.H*1000*(pred-true)[wet_mask].mean()
                entry[g+"_wet_amplitude"] = (pred[wet_mask]*true[wet_mask]).sum()/np.square(true[wet_mask]).sum()
                zones = dict(masks, dry_neg=masks["dry_exterior"] & (pred < 0),
                             dry_nonneg=masks["dry_exterior"] & (pred >= 0))
                sse[g] = {k: err[m].sum() for k,m in zones.items()}
                for k,m in zones.items():
                    entry[g+"_"+k+"_sse_share_pct"] = 100*sse[g][k]/err.sum()
                    if k in REGIONS:
                        entry[g+"_"+k+"_rmse_mm"] = d.gc.H*1000*np.sqrt(err[m].mean())
            entry["interp_pp"] = entry["hybrid_pct"]-entry["mlp_pct"]
            scale = 1e4/den/(entry["hybrid_pct"]+entry["mlp_pct"])
            for k in zones:
                entry[k+"_pp"] = scale*(sse["hybrid"][k]-sse["mlp"][k])
            np.testing.assert_allclose(sum(entry[k+"_pp"] for k in REGIONS), entry["interp_pp"])
            np.testing.assert_allclose(entry["dry_neg_pp"]+entry["dry_nonneg_pp"], entry["dry_exterior_pp"])
            rows.append(entry)
    raw = pd.DataFrame(rows)
    ag = raw.groupby("percent")[list(raw)[2:]]
    sm = ag.mean().join(ag.std(ddof=1).add_suffix("_sd")).reset_index()
    OUT.mkdir(exist_ok=True, parents=True)
    raw.to_csv(OUT / "interp_by_seed.csv", index=False)
    sm.to_csv(OUT / "interp_summary.csv", index=False)
    print(sm[["percent", "interp_pp", "front_pp", "wet_interior_pp", "dry_exterior_pp",
              "dry_neg_pp", "dry_nonneg_pp"]].to_string(index=False))
    print(sm.loc[0, [k+"_share_pct" for k in REGIONS]])
    return raw, sm


def plot(raw, sm):
    from figures import plt, INK, RUST, BLUE, SOFT
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    fig = plt.figure(figsize=(12.6, 5.35), facecolor="white")
    fig.text(.04,.912,"액막 내부에서 벌어지는 보간 오차 차이",color=INK,fontsize=18,weight="bold")
    fig.text(.04,.847,"0.05–7초 보간 시험점 14만 개   ·   30,000회 학습   ·   시드 17, 29, 43 평균",color=SOFT,fontsize=10.5)
    ax = fig.add_axes([.085, .212, .409, .463])
    cols = ["wet_interior_pp","front_pp","dry_exterior_pp","interp_pp"]
    values = sm[cols].values
    cmap=LinearSegmentedColormap.from_list("diff",["#3d81af","#f7f9fa","#de7950"])
    ax.imshow(values, cmap=cmap, norm=Normalize(vmin=-3,vmax=3,clip=True),aspect="auto")
    for r,x in enumerate(values):
        for c,v in enumerate(x):
            ax.text(c,r,f"{v:+.2f}",va="center",ha="center",size=12,weight="bold" if c in (0,3) else "normal",color="#ffffff" if v< -2.7 else INK)
    ax.axvline(2.5, lw=3, color="white")
    ax.set_xticks(range(4), ["젖은 내부","전선 띠","마른 외부","전체"])
    ax.set_yticks(range(5), [f"{p}%" for p in sm.percent])
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=6,labelsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(.04,.75,"보간 상대 오차 차이에 대한 기여도 (%p)",fontsize=12.8,weight="bold")
    ax = fig.add_axes([.589,.212,.37,.463])
    for g,l,c,m in (("mlp","MLP",BLUE,"o"),("hybrid","Hybrid",RUST,"D")):
        col = g+"_wet_interior_rmse_mm"
        ax.errorbar(sm.percent, sm[col], yerr=sm[col+"_sd"], color=c, label=l, marker=m,
                    linewidth=2,ms=6,elinewidth=1.25,capsize=4)
    ax.set_xscale("log")
    ax.set_xticks(sm.percent, [str(p)+"%" for p in sm.percent])
    ax.set_xticks([],minor=True)
    ax.grid(axis="y",color="#dce6eb",lw=.7)
    ax.set_axisbelow(True)
    ax.set_xlim(.72,139)
    upper = max((sm[g+"_wet_interior_rmse_mm"]+sm[g+"_wet_interior_rmse_mm_sd"]).max() for g in GROUPS)
    ax.set_ylim(.172, max(.47, upper+.025))
    ax.spines[["left","right","top"]].set_visible(False)
    ax.tick_params(length=0,pad=6,labelsize=10)
    fig.text(.55,.75,"젖은 내부의 두께 RMSE (mm)",fontsize=12.8,weight="bold")
    ax.legend(frameon=False,loc="upper right",ncol=2,fontsize=10)
    fig.text(.04,.086,"왼쪽은 Hybrid − MLP입니다. 세 구역의 기여도를 합하면 전체 차이가 됩니다. 파랑은 Hybrid의 오차 감소, 주황은 증가를 뜻합니다.",fontsize=10,color=INK)
    fig.text(.04,.033,"전선 띠는 3×3 이웃에 0.08 mm 이상과 미만이 공존하는 셀입니다. 오른쪽 오차 막대는 시드 간 표본 표준편차입니다.",fontsize=9.2,color=SOFT)
    fig.text(.96,.033,"그림 작성 지원 · OpenAI Codex",fontsize=8.4,color=SOFT,ha="right")
    fig.savefig(OUT / "interp_regions.png", dpi=155,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(*analyze())
