"""Post-hoc paired comparison of movement, start state and film support.
OpenAI Codex assisted with implementation, figures and interpretation.
Run from PDEPlayground with python -B hw2/budget_future.py. No training.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / "artifacts" / "hw2_005"
ROOT = BASE / "study30"
OUT = ROOT / "budget_diagnostics"
BUDGETS = (1, 3, 10, 30, 100)
SEEDS = (17, 29, 43)
GROUPS = ("mlp", "hybrid")


def energy(x):
    return (x * x).sum(dtype=np.float64)


def rel(err, ref):
    return 100 * np.sqrt(energy(err) / energy(ref))


def one_fit(item, h, t, index):
    path = Path(item["path"])
    result = json.loads((path / "result.json").read_text(encoding="utf-8"))
    assert result["activation"] == "tanh" and result["updates"] == 30000
    assert all(result[k] == item[k] for k in ("group", "percent", "seed"))
    with np.load(path / "prediction.npz") as z:
        p = z["frames"].astype(np.float64)
        np.testing.assert_array_equal(z["times_s"], t)
    assert np.isfinite(p).all() and p.shape == h.shape == (201,96,96)
    frame = np.arange(1, 141)[:, None]
    yy, xx = np.divmod(index, 96)
    inside = (frame, yy, xx)
    late = (frame[-60:], yy[-60:], xx[-60:])
    future = (frame[-60:]+60, yy[-60:], xx[-60:])
    f = h[141:]
    wet = f >= .08 / 4  # h is in units of 4 mm, threshold 0.08 mm
    a = p[140] - h[140]                           # 7 s state error
    movement = p[141:] - p[140]
    truth = f - h[140]
    b = movement - truth                         # change error after 7 s
    err = p[141:] - f
    np.testing.assert_allclose(err, a+b, rtol=0, atol=1e-14)
    k = 100**2 / energy(f)
    start2 = k * len(f) * energy(a)
    change2 = k * energy(b)
    cross2 = 2*k*np.sum(a*b)
    projection = np.sum(movement*truth)/energy(truth)
    parallel2 = k*(projection-1)**2*energy(truth)
    orthogonal2 = k*energy(movement-projection*truth)
    np.testing.assert_allclose(parallel2+orthogonal2,change2,rtol=1e-12)
    future_pct = rel(err, f)
    wet2 = k * energy(err[wet])
    dry2 = k * energy(err[~wet])
    np.testing.assert_allclose([start2+change2+cross2, wet2+dry2],
                               future_pct**2, rtol=1e-12)
    row = {key:item[key] for key in ("group", "percent", "seed")}
    row.update(interp_pct=rel(p[inside]-h[inside], h[inside]),
               matched_late_pct=rel(p[late]-h[late], h[late]),
               matched_future_pct=rel(p[future]-h[future], h[future]),
               at7_pct=rel(a,h[140]), future_pct=future_pct,
               freeze_pct=rel(p[140]-f,f), predicted_change_pct=rel(movement,f),
               actual_change_pct=rel(truth,f), change_error_pct=rel(b,f),
               motion_cos=np.sum(movement*truth)/np.sqrt(energy(movement)*energy(truth)),
               projection=projection, orthogonal_pct=np.sqrt(orthogonal2),
               parallel_error_pct=np.sqrt(parallel2),
               orthogonal_squared=orthogonal2, parallel_squared=parallel2,
               start_squared=start2, change_squared=change2, cross_squared=cross2,
               dry_squared=dry2, wet_squared=wet2, dry_share_pct=100*dry2/future_pct**2,
               dry_rmse_mm=4*np.sqrt(np.mean(err[~wet]**2)),
               wet_rmse_mm=4*np.sqrt(np.mean(err[wet]**2)))
    np.testing.assert_allclose([row["interp_pct"],row["future_pct"]],
                               [100*result[k] for k in ("interp","future")], atol=1e-8, rtol=1e-10)
    return row


def paired(raw):
    frame = raw.set_index(["group","percent","seed"])
    assert len(frame) == len(BUDGETS)*len(SEEDS)*len(GROUPS) and frame.index.is_unique
    records = []
    for p in BUDGETS:
        for s in SEEDS:
            mlp, hybrid = [frame.loc[(g,p,s)] for g in GROUPS]
            denom = mlp.future_pct + hybrid.future_pct
            diff = hybrid - mlp
            row = dict(percent=p, seed=s)
            for k in ("interp","matched_late","matched_future","at7","future",
                      "freeze","predicted_change","change_error"):
                row[k+"_pp"] = diff[k+"_pct"]
            for k in ("start","change","cross","wet","dry","parallel","orthogonal"):
                row[k+"_pp"] = diff[k+"_squared"] / denom
            np.testing.assert_allclose(row["parallel_pp"]+row["orthogonal_pp"],
                                       row["change_pp"],rtol=1e-12,atol=1e-11)
            np.testing.assert_allclose([row["start_pp"]+row["change_pp"]+row["cross_pp"],
                                        row["wet_pp"]+row["dry_pp"]], row["future_pp"],
                                       rtol=1e-12, atol=1e-11)
            records.append(row)
    return pd.DataFrame(records)


def summarize(raw, indexes):
    values = [k for k in raw if k not in [*indexes, "seed"]]
    grouped = raw.groupby(indexes, sort=False)[values]
    assert grouped.size().eq(len(SEEDS)).all()
    return grouped.mean().join(grouped.std(ddof=1).add_suffix("_sd")).reset_index()


def compute():
    with np.load(BASE/"reference.npz") as z:
        h, t, idx = z["frames"].astype(float), z["times_s"], z["interp_idx"]
    np.testing.assert_allclose(t, np.arange(201)/20)
    assert idx.shape == (140,1000)
    items = json.loads((ROOT/"manifest.json").read_text(encoding="utf-8"))
    raw = pd.DataFrame([one_fit(i,h,t,idx) for i in items if i["group"] in GROUPS])
    pair = paired(raw)
    means = summarize(raw,["group","percent"])
    effects = summarize(pair,["percent"])
    OUT.mkdir(exist_ok=True)
    for name,data in [("by_seed",raw),("summary",means),("paired",pair),("paired_summary",effects)]:
        data.to_csv(OUT/f"future_{name}.csv", index=False,encoding="utf-8-sig")
    print(effects[["percent","interp_pp","matched_late_pp","matched_future_pp","at7_pp",
                   "future_pp","start_pp","change_pp","cross_pp","dry_pp","wet_pp"]].round(3).to_string(index=False))
    print(means[["group","percent","projection","parallel_error_pct","orthogonal_pct",
                 "motion_cos","freeze_pct","future_pct"]].round(3).to_string(index=False))
    print(effects[["percent","parallel_pp","orthogonal_pp"]].round(3).to_string(index=False))
    return raw,pair,means,effects


def plot(means, effects):
    from figures import plt, INK, SOFT
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator
    colors = ("#1b5a99", "#ca5321")
    fig = plt.figure(figsize=(13.5, 7.65), facecolor="white")
    fig.text(.04, .923, "7초 이후 두께 변화가 외삽 오차에 미친 영향", size=19, weight="bold")
    fig.text(.041,.868,"최종 30,000회  ·  시드 17, 29, 43 평균 ± 표본 표준편차  ·  가로축은 관측점 비율 (로그 눈금)", color=SOFT, size=11)
    markers = ("o","D")
    fig.legend([Line2D([],[],color=c,marker=m,lw=2.2,ms=7) for c,m in zip(colors,markers)],
               ["MLP", "Hybrid"], frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(.965,.964), fontsize=12)
    tests=[("at7_pct","①  7초 두께장 오차", "상대 L₂ (%)", (15,51), [15,25,35,45]),
           ("change_error_pct","②  이후 변화량 오차", "미래 FVM 대비 (%)", (15,85), [20,40,60,80]),
           ("orthogonal_pct","③  실제 변화와 직교하는 성분", "미래 FVM 대비 (%)", (15,85), [20,40,60,80])]
    for col,(key,title,yl,limits,ticks) in enumerate(tests):
        ax=fig.add_axes([.081+.314*col,.518,.249,.253])
        ax.set_title(title,loc="left",fontsize=12.4,pad=12,weight="bold")
        ax.set_xscale("log")
        ax.set_xticks(BUDGETS, [f"{p}%" for p in BUDGETS])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set(xlim=(.62,161),ylim=limits,yticks=ticks)
        ax.tick_params(length=0,pad=6,labelsize=10)
        ax.set_ylabel(yl,size=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dce5eb",lw=.8)
        ax.spines[["top","left","right"]].set_visible(False)
        if key=="change_error_pct":
            ax.axhline(means.actual_change_pct.iloc[0],color=SOFT,ls="--",lw=1)
        for i,g in enumerate(GROUPS):
            r=means[means.group==g].sort_values("percent")
            ax.errorbar(r.percent,r[key],yerr=r[key+"_sd"],ls="-",lw=2.2,elinewidth=1.2,capsize=3.5,
                        ms=7,marker=markers[i],color=colors[i],markeredgecolor="white",markeredgewidth=1)
    fig.text(.041,.420,"외삽 오차 차이의 분해    |    Hybrid - MLP, %p",weight="bold",size=13)
    fig.text(.963,.420,"음수는 Hybrid에 유리",ha="right",color=SOFT,size=10.5)
    rows=effects.set_index("percent").loc[list(BUDGETS)]
    cols=["start_pp","parallel_pp","orthogonal_pp","cross_pp","future_pp"]
    ax=fig.add_axes([.041,.136,.922,.257])
    ax.set_axis_off()
    cells=[[str(p)+"%"]+[f"{rows.loc[p,k]:+.2f}" for k in cols] for p in BUDGETS]
    tb=ax.table(cellText=cells,colLabels=["관측점 비율","7초 상태","변화량 중 평행 성분","변화량 중 직교 성분","상태 × 변화 교차항","합계"],
                colWidths=[.13,.14,.20,.20,.19,.14],cellLoc="center",loc="center",bbox=[0,0,1,1])
    tb.auto_set_font_size(False)
    tb.set_fontsize(10.8)
    for (i,j),cell in tb.get_celld().items():
        cell.set_linewidth(0)
        if i==0:
            cell.set_facecolor("#193a52")
            cell.set_text_props(color="white",weight="bold")
        else:
            cell.set_facecolor(("#f0f5f8" if i%2 else "#fafcfd") if j!=3 else "#fdece4")
            if j in (0,3,5):
                cell.set_text_props(weight="bold",color=colors[1] if j in (3,5) else INK)
    fig.text(.041,.085,"②의 점선은 7초 예측을 유지할 때의 변화량 오차입니다. ③은 60개 미래 시각을 모은 FVM 변화 벡터에 수직인 예측 변화의 크기입니다.",size=10,color=SOFT)
    fig.text(.041,.046,"각 차이는 같은 시드의 제곱 오차 차를 두 모델의 상대 오차 합으로 나누어 계산했습니다. 반올림으로 합계가 다를 수 있습니다.",size=9.5,color=SOFT)
    fig.text(.963,.046,"작성 지원  ·  OpenAI Codex",color=SOFT,size=9,ha="right")
    fig.savefig(OUT/"future_decomposition.png",dpi=140,facecolor="white")
    plt.close(fig)


def report(raw,pair,means,effects):
    head = means[means.percent==10].set_index("group")
    def contrast(key):
        return " → ".join(f"{head.loc[g,key]:.2f} ± {head.loc[g,key+'_sd']:.2f}" for g in GROUPS)
    def summary(row,key):
        return f"{row[key]:+.2f} ± {row[key+'_sd']:.2f}"
    x = effects.set_index("percent").loc[10]
    cols = ("start_pp","parallel_pp","orthogonal_pp","cross_pp","future_pp")
    lines = [f"| {r.percent:.0f}% | " + " | ".join(summary(r,k) for k in cols) + " |"
             for _,r in effects.iterrows()]
    md = f"""# 보간 순위가 뒤집힌 이유를 외삽 오차에서 추적하기

고정 가중치 Hybrid와 MLP의 같은 시드끼리 비교했다. 최종 30,000회 가중치를 사용했고, 시드 17·29·43의 산술평균 ± 표본 표준편차를 표시했다. 표의 부호는 Hybrid에서 MLP를 뺀 값이다.

![외삽 오차의 상태·변화량 분해](future_decomposition.png)

## 10%에서 무엇이 달라졌나

1. **시험점 구성을 통일해도 순위가 바뀌었다.** 4.05–7초 각 시각의 미관측 1,000점과 그로부터 3초 뒤 같은 좌표를 평가했다. 모델 간 오차 차이가 {summary(x,'matched_late_pp')}%p에서 {summary(x,'matched_future_pp')}%p로 바뀌었다. 보간은 일부 좌표, 외삽은 전체 영역을 쓴 차이만으로 결과를 설명하기 어렵다.
2. **7초 상태는 비슷했지만 이후 변화가 달랐다.** 7초 전체 격자 오차는 MLP에서 Hybrid로 {contrast('at7_pct')}%였다. 예측 두께 변화의 크기는 {contrast('predicted_change_pct')}%, 변화량 오차는 {contrast('change_error_pct')}%였다. 두 변화량 지표는 모두 7.05–10초 FVM 노름으로 정규화했다. 7초 예측을 고정한 경우 변화량 오차는 {head.actual_change_pct.iloc[0]:.2f}%다. 7초 상태 오차까지 포함한 미래 두께장에서도 30건 중 {int((raw.freeze_pct<raw.future_pct).sum())}건이 자기 7초 고정 예측보다 오차가 컸다.
3. **실제 변화와 직교하는 성분이 작아졌다.** FVM 변화량을 따라간 계수는 {contrast('projection')}이며 이상값은 1이다. 예측 변화 중 실제 변화와 직교하는 부분의 상대 크기는 {contrast('orthogonal_pct')}%다. 이 부분이 줄어든 경우는 전체 15쌍 중 {int((pair.orthogonal_pp<0).sum())}쌍이었다. 10%에서 FVM 변화에 평행한 성분의 오차는 오히려 증가했다. 여기서 직교는 전체 시공간 벡터의 내적을 말한다. 유체의 진행 방향을 가리키지 않는다.
4. **거의 마른 영역에서 큰 차이가 났다.** FVM 두께 0.08 mm 미만인 셀의 기여는 {summary(x,'dry_pp')}%p, 나머지 영역은 {summary(x,'wet_pp')}%p였다. 둘의 합이 전체 차이다. 이 공간 분해와 아래의 시간 분해는 동일한 오차에 대한 두 가지 분석이므로 서로 합산하지 않는다.

## 미래 상대 L₂ 차이에 대한 기여도 (%p)

| 관측점 | 7초 상태 | 실제 변화에 평행 | 실제 변화에 직교 | 상태·변화 교차항 | 전체 차이 |
|---|---:|---:|---:|---:|---:|
"""+"\n".join(lines)+"""

7초 상태의 오차 a = p(7)−h(7)를 미래 60장에 반복한다. 시간에 따른 변화량을 Δp = p(t)−p(7), Δh = h(t)−h(7)로 두면 변화량의 오차는 b = Δp−Δh다. 모델별 미래 상대 오차의 제곱은 100²(‖a‖² + ‖b‖² + 2⟨a,b⟩)/‖h‖²이며 분모는 60장 전체 FVM 에너지다. 7초 한 장의 상대 오차와 표의 7초 상태 기여도는 분모와 의미가 다르다.

계수 α = ⟨Δp,Δh⟩/‖Δh‖²를 구하면 ‖b‖² = (α−1)²‖Δh‖² + ‖Δp−αΔh‖²로 분리된다. 각 항에서 두 모델의 정규화한 제곱 오차 차를 구한 뒤 같은 시드의 두 미래 상대 오차 합으로 나눴다. 항들을 더하면 백분율의 차이가 정확히 복원된다. 표준편차는 각 항과 합계에 대해 시드별 값을 먼저 만든 뒤 계산했다.

기존 예측 배열로 계산한 보간·외삽과 각 실행의 result.json 지표가 일치하는지 검사했다. 시드별 전체 차이를 시간·공간 두 방식으로 복원해 원래 차이와 대조했다. 모델은 절대 시간 좌표를 받아 각 시각의 두께를 직접 출력한다. 7초의 출력을 다음 시각에 입력하는 구조가 아니다. 이 사후 분해는 오차의 출처를 보여주며 물리 항이 원인인지, 가중치 조절로 개선할 수 있는지는 별도 통제 실험이 필요하다.

[모델별 원자료](future_by_seed.csv) · [모델별 집계](future_summary.csv) · [시드별 차이](future_paired.csv) · [차이 집계](future_paired_summary.csv)

AI 활용 고지 · OpenAI Codex가 분석 코드와 검증, 그림 및 문서 작성을 도왔다.
"""
    (OUT/"future_notes.md").write_text(md,encoding="utf-8")


if __name__=="__main__":
    raw,pair,means,effects = compute()
    plot(means,effects)
    report(raw,pair,means,effects)
