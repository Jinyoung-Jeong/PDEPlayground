"""Summarize and plot Part A Tanh 10% vs 100%, using paired seeds."""
# AI use: OpenAI Codex assisted with the plots and numerical checks.
import csv
import json
import numpy as np

if __package__:
    from . import design as d
    from .figures import plt, BLUE, RUST, SOFT, INK
else:
    import design as d
    from figures import plt, BLUE, RUST, SOFT, INK

ROOT = d.OUT / "part_a_30k" / "tanh"
OUT = ROOT / "data_comparison"
SETS = [(100, BLUE), (10, RUST)]
NAMES = ("train", "val", "interp", "future")
TITLES = ["Training   ·   학습", "Validation   ·   검증", "Interpolation   ·   보간", "Extrapolation   ·   시간 외삽"]
STEPS = np.arange(0, 30001, 100)


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_case(pct, seed):
    folder = ROOT / "runs" / f"mlp_p{pct}_t140_s{seed}"
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    expected = dict(activation="tanh", seed=seed, group="mlp", updates=30000,
                    percent=pct, labels=560*pct, observed_frames=140, ic_bc=0, residual="none")
    assert all(result[k]==v for k,v in expected.items())
    hist = np.genfromtxt(folder / "history.csv", names=True, delimiter=",")
    tests = np.genfromtxt(OUT / f"checkpoints_p{pct}_s{seed}.csv", names=True, delimiter=",")
    np.testing.assert_array_equal(hist["step"], STEPS)
    np.testing.assert_array_equal(tests["step"], STEPS[::5])
    assert (tests["percent"]==pct).all() and (tests["seed"]==seed).all()
    curves = dict(train=hist["train_rel_l2"]*100, val=hist["val"]*100,
                  interp=tests["interp_pct"], future=tests["future_pct"])
    for k in NAMES:
        assert np.isfinite(curves[k]).all()
        np.testing.assert_allclose(curves[k][-1], 100*result["train_rel_l2" if k=="train" else k])
    return curves


def summarize():
    series, per_run, detail, summary = {}, [], [], []
    for pct, _ in SETS:
        values = [read_case(pct, s) for s in d.SEEDS]
        series[pct] = {k:np.stack([v[k] for v in values]) for k in NAMES}
        for seed, metrics in zip(d.SEEDS,values):
            per_run.append(dict(percent=pct,seed=seed,labels=pct*560,
                                **{k+"_pct":metrics[k][-1] for k in NAMES},
                                gap_pp=metrics["val"][-1]-metrics["train"][-1]))
            for j, step in enumerate(STEPS):
                detail.append(dict(percent=pct,seed=seed,step=step,
                                  train_pct=metrics["train"][j],val_pct=metrics["val"][j],
                                  interp_pct=metrics["interp"][j//5] if j%5==0 else "",
                                  future_pct=metrics["future"][j//5] if j%5==0 else ""))
    for j,step in enumerate(STEPS):
        row = {"step":step}
        for key in NAMES:
            idx = j if key in ("train","val") else j//5
            missing = key in ("interp","future") and j%5
            a,b = (series[p][key][:,idx] for p in (100,10))
            for suffix, numbers in (("100_pct",a),("10_pct",b),("delta_pp",b-a)):
                row[f"{key}_{suffix}"] = "" if missing else numbers.mean()
                row[f"{key}_{suffix}_sd"] = "" if missing else numbers.std(ddof=1)
        summary.append(row)
    save("curves.csv",summary)
    save("by_seed.csv",per_run)
    save("history_by_seed.csv",detail)
    for key in NAMES:
        a,b = (series[p][key][:,-1] for p in (100,10))
        print(key, *(f"{x.mean():.4f} +/- {x.std(ddof=1):.4f}" for x in (a,b,b-a)),
              "paired 10-100", (b-a).round(3))
    return series


def plot(series, close=False):
    fig,axes = plt.subplots(2,2,figsize=(12.5,8.1))
    fig.subplots_adjust(top=.794,bottom=.14,left=.085,right=.97,hspace=.45,wspace=.17)
    fig.text(.045,.931, "Part A   |   Tanh MLP의 학습 데이터 비율별 오차" if not close else
             "Part A   |   마지막 10,000회의 오차 변화", weight="bold",size=18)
    fig.text(.045,.881, "선은 시드 3개의 평균, 음영은 ±1 표준편차입니다. 각 패널의 숫자는 30,000회에서 측정한 평균 오차입니다.",size=11,color=SOFT)
    for index,(ax,key) in enumerate(zip(axes.flat,NAMES)):
        values = series[100][key], series[10][key]
        axis_x = STEPS/1000 if index<2 else STEPS[::5]/1000
        rows = axis_x >= (20 if close else 0)
        x = axis_x[rows]
        ax.set_title(TITLES[index],loc="left",pad=12,weight="bold",size=12.4)
        for j, ((pct,color), v) in enumerate(zip(SETS,values)):
            mu = v[:,rows].mean(0)
            sd = v[:,rows].std(0,ddof=1)
            ax.fill_between(x,mu-sd,mu+sd,color=color,alpha=.14,linewidth=0)
            ax.plot(x,mu,color=color,lw=2.1,ls="-" if pct==100 else (0,(4,1.8)),
                    label=f"{pct}%   ·   {pct*560:,}점",zorder=4)
            ax.scatter(x[-1],mu[-1],color=color,s=30,zorder=5,clip_on=False)
            ax.text(.806+j*.19,1.065,f"{mu[-1]:.2f}%",weight="bold",color=color,
                    ha="right",transform=ax.transAxes,size=11.5)
        if close:
            ax.set_xlim(20,30)
            ax.set_xticks(np.arange(20,31,2))
            ax.margins(y=.12)
        else:
            ax.set_xlim(0,30)
            ax.set_xticks(np.arange(0,31,5))
            ax.set_yscale("log")
            ax.set_ylim(14,235 if index==3 else 145)
            ticks=[15,20,30,40,60,100]+([200] if index==3 else [])
            ax.set_yticks(ticks, labels=ticks)
            ax.minorticks_off()
        ax.tick_params(length=0,pad=6)
        ax.grid(axis="y",color="#DCE5E8",linewidth=.75)
        ax.set_axisbelow(True)
        ax.spines[["right","top"]].set_visible(False)
        if index%2==0:
            ax.set_ylabel("상대 L₂ 오차 (%)")
        if index>=2:
            ax.set_xlabel("학습 횟수 (천 회)")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.975,.968),
               frameon=False,ncol=2,fontsize=11)
    fig.text(.047,.053,"상단은 학습·검증 전체 표본에서 100회마다, 하단은 학습 종료 후 저장된 가중치로 500회마다 계산했습니다.",color=SOFT,size=10)
    fig.text(.047,.022,"보간은 0.05–7초의 미관측점 140,000개, 외삽은 7.05–10초의 전체 552,960점입니다.  " +
             ("패널별로 세로축 범위가 다릅니다." if close else "세로축은 로그 눈금입니다."),color=SOFT,size=10)
    fig.savefig(OUT/("late.png" if close else "comparison.png"),dpi=150)
    plt.close(fig)


def forecast():
    """Evaluate pooled one-second forecast errors and per-frame errors separately."""
    with np.load(d.OUT / "reference.npz") as z:
        ref = z["frames"][141:]
        times = z["times_s"][141:]
    windows, records = [], []
    fig, ax = plt.subplots(figsize=(10.8,5.6))
    fig.subplots_adjust(left=.095,right=.93,bottom=.19,top=.77)
    fig.text(.055,.9,"7초 이후 액막 두께의 시간별 외삽 오차",size=17,weight="bold")
    fig.text(.055,.835,"두 모델 모두 Tanh로 30,000회 학습했습니다. 선은 시드 3개의 평균, 음영은 ±1 표준편차입니다.",color=SOFT)
    energy = (ref**2).sum((1,2))
    for pct,color in SETS:
        traces = []
        for seed in d.SEEDS:
            folder = ROOT / "runs" / f"mlp_p{pct}_t140_s{seed}"
            with np.load(folder / "prediction.npz") as z:
                sse = ((z["frames"][141:]-ref)**2).sum((1,2))
            errors = 100*np.sqrt(sse/energy)
            traces.append(errors)
            for t,e in zip(times,errors):
                records.append(dict(percent=pct,seed=seed,time_s=t,rel_l2_pct=e))
            for k in (0,20,40):
                window = slice(k,k+20)
                windows.append(dict(percent=pct,seed=seed,start_s=times[k],end_s=times[k+19],
                                    rel_l2_pct=100*np.sqrt(sse[window].sum()/energy[window].sum())))
        mean = np.mean(traces,axis=0)
        sd = np.std(traces,axis=0,ddof=1)
        ax.plot(times,mean,color=color,lw=2.5,ls="-" if pct==100 else "--",label=f"{pct}%   ·   {pct*560:,}점")
        ax.fill_between(times,mean-sd,mean+sd,color=color,alpha=.14,linewidth=0)
        ax.text(10.025,mean[-1],f"{mean[-1]:.2f}%",va="center",color=color,weight="bold")
    ax.set(xlim=(7,10.35),xticks=np.arange(7,10.1,.5),xlabel="물리 시간 (초)",ylabel="상대 L₂ 오차 (%)")
    ax.legend(loc="upper left",ncol=2,frameon=False)
    ax.grid(axis="y",color="#DCE5E8")
    ax.spines[["right","top"]].set_visible(False)
    fig.text(.055,.036,"각 시각의 96 × 96개 전체 셀에서 계산했습니다. 오른쪽 숫자는 10초 한 시각의 오차입니다.",color=SOFT,size=10)
    fig.savefig(OUT / "forecast.png",dpi=145)
    plt.close(fig)
    save("future_by_time.csv",records)
    save("future_by_second.csv",windows)


if __name__=="__main__":
    series = summarize()
    plot(series)
    plot(series,close=True)
    forecast()
