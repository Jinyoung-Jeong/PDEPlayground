"""Rebuild Part C pictures from the measured CSV files in a plotting-only process.
OpenAI Codex assisted with implementation and analysis.
"""
import os
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize

from c30data import d, OUT, GROUPS, MM, save

INK, BLUE, RED, TEAL, GOLD, GREY = "#172e46", "#2464ad", "#c04427", "#087e74", "#a36809", "#647587"
PALETTE = dict(hybrid=BLUE, mlp=RED, physics=TEAL, conditions=GOLD)
LABELS = dict(hybrid="Hybrid", mlp="MLP", physics="Physics only", conditions="Data + IC·BC")
COST = ["data_ms", "conditions_ms", "extra_values_ms", "strong_ms"]
BANDS = [("low","저",TEAL), ("mid","중",BLUE), ("high","고",RED)]
TERMS = dict(data=BLUE, ic=TEAL, bc=GOLD, pde=RED)
FONTS = {f.name for f in font_manager.fontManager.ttflist}
KO = next((k for k in ("Malgun Gothic", "Noto Sans CJK KR", "AppleGothic", "NanumGothic")
           if k in FONTS), None)
if KO is None:
    raise SystemExit("Install a Korean font (e.g. Noto Sans CJK KR) before plotting.")


def theme(size):
    plt.rcParams.update({"font.family":["DejaVu Sans", KO], "font.size":size,
        "axes.titleweight":"bold", "axes.titlesize":size+1, "axes.titlepad":9,
        "axes.titlelocation":"left", "axes.labelsize":size, "axes.labelcolor":INK,
        "text.color":INK, "axes.edgecolor":"#b3c0ca", "axes.spines.top":False,
        "axes.spines.right":False, "axes.axisbelow":True, "xtick.color":INK, "ytick.color":INK,
        "axes.unicode_minus":True, "xtick.major.size":3, "ytick.major.size":3,
        "legend.frameon":False, "legend.fontsize":size-1, "legend.handlelength":1.6,
        "legend.columnspacing":1.1, "legend.handletextpad":.4, "lines.linewidth":2.1,
        "grid.color":"#dce4ea", "grid.linewidth":.8, "figure.facecolor":"white"})


def table(name, summary=True, group=None):
    df = pd.read_csv(OUT / (name + ("_summary" if summary else "") + ".csv"))
    if group:
        df = df.loc[df.group == group]
    return df


def finish(fig, name, note=None):
    if note:
        fig.text(.015, .01, note, fontsize=10, color=GREY, va="bottom")
    fig.savefig(OUT / ("c30_" + name + ".png"), dpi=260 if name=="summary" else 175,
                bbox_inches="tight", pad_inches=.09,
                metadata={"Description":"OpenAI Codex assisted with analysis and plotting."})
    plt.close(fig)


def export_controls():
    """One row per trained control, plus paired differences on the same seed."""
    idx = ["group","seed"]
    def select(name, where, columns):
        return table(name,False).query(where).set_index(idx)[columns]
    f = select("front", "step==30000", ["width_mm","slope","x50_abs_error_mm"])
    for band, _, _ in BANDS:
        v = select("spectra", f"step==30000 and band=='{band}'", ["rel_pct"])
        f[band+"_pct"] = v.rel_pct
    v = select("region", "period=='7s' and region=='front'", ["rmse_mm","sse_pct","residual_sq_pct"])
    f = f.join(v.add_prefix("front_"))
    f = f.join(select("residual", "period=='7s'", ["rmse_mm","residual_rms","error_residual_corr"]))
    for phase,label in [("0-1s","first_s"),("6-7s","last_train_s"),("7s","t7"),("future","future")]:
        v = select("time_period", f"period=='{phase}'", ["rel_pct","frozen_pct"])
        f[label+"_pct"] = v.rel_pct
    f["frozen_future_pct"] = v.frozen_pct
    f["logged_update_ms"] = table("timing_logged",False).set_index(idx).median_ms
    assert f.shape[0] == 12 and np.isfinite(f.values).all()
    save("controls", f.reset_index(), ["group"])
    contrasts = []
    for group, baseline in [("hybrid","mlp"), ("conditions","mlp"), ("hybrid","conditions"),
                            ("hybrid","physics")]:
        diff = f.loc[group] - f.loc[baseline]
        diff.columns = [k.replace("_pct","_pp") for k in diff.columns]
        contrasts.append(diff.reset_index().assign(contrast=group+"_minus_"+baseline))
    save("paired",pd.concat(contrasts,ignore_index=True),["contrast"])


def steps(ax, title, ylabel=None, compact=False):
    ax.set(xlim=(0,30), xticks=[0,10,20,30], xlabel="갱신 횟수 (천 회)" if not compact else None)
    ax.set_title(title)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(axis="y")


def line(ax, df, key, color, label, x="step", shade=True, **kwargs):
    a = df[x].to_numpy() / (1000 if x=="step" else 1)
    m, s = [df[key+k].to_numpy() for k in ("_mean","_std")]
    if shade:
        ax.fill_between(a, m-s, m+s, color=color, lw=0, alpha=.13)
    ax.plot(a, m, color=color, label=label, **kwargs)


def marks(ax):
    ax.axvspan(7,10,color="#f9efe5", zorder=-1)
    ax.axvline(7,color=GREY,ls=":",lw=1.4)
    ax.grid(axis="y")
    ax.set(xlim=(0,10), xticks=[0,2,4,7,10])


def meanmap(maps, group, key):
    return np.mean([np.abs(maps[f"{group}_{s}_{key}"]) for s in d.SEEDS], axis=0)


def mapview(ax, maps, g, key, vmax=None, compact=False):
    a = meanmap(maps, g, key)
    im = ax.imshow(a, origin="lower", extent=(0,200,0,200), cmap="magma",
                   vmin=0, vmax=vmax, interpolation="nearest")
    # Draw the actual FVM wet contour at cell centers, not the outer edge of the mask.
    xy = (np.arange(96)+.5)*200/96
    ax.contour(xy, xy, maps["ref"], levels=[d.WET], colors=["#8bfded"], linewidths=.7)
    if compact:
        ax.set_axis_off()
    else:
        ax.set(xticks=[0,100,200], yticks=[0,100,200], xlabel="x (mm)", ylabel="y (mm)")
    return im


def summary(integral=None, explicit_path=None):
    theme(13.5)
    fig, grid = plt.subplots(2, 3, figsize=(13.6,5.6))
    fig.subplots_adjust(left=.048, right=.992, top=.925, bottom=.087, wspace=.24, hspace=.5)
    ax = grid[0,0]
    df = table("spectra", group="hybrid")
    for b, label, color in BANDS:
        q = df.loc[df.band == b]
        line(ax,q,"rel_pct",color,label)
        ax.text(30.7,q.rel_pct_mean.iloc[-1],label,color=color,va="center",weight="bold")
    steps(ax,"1   주파수별 상대오차 (%)", compact=True)
    ax.set(xlim=(0,33),ylim=(0,110),yticks=[0,50,100])
    ax.set_xticks([0,10,20,30],["0","1만","2만","3만 회"])
    ax = grid[0,1]
    g = table("gradient_fixed", False)
    for _, f in g.groupby("seed"):
        ax.scatter(f.step/1000,f.cos_data_pde,s=14,color=BLUE,alpha=.38,edgecolors="none")
    ax.axhline(0,color=GREY,ls="--",lw=1.2)
    steps(ax,"2   데이터·PDE 기울기 코사인",compact=True)
    ax.set_xticks([0,10,20,30],["0","1만","2만","3만 회"])
    ax.axvline(15,color=GREY,lw=1,ls=":")
    ax.set(ylim=(-1,1.1),yticks=[-1,0,1])
    phases = table("gradient_phases",False)
    early, late = [int(phases[phases.phase==p].n_negative.sum()) for p in ("early","late")]
    ax.text(.98,.91,f"음수  {early}/90 → {late}/90",ha="right",va="top",transform=ax.transAxes,
            fontsize=12.5,bbox=dict(fc="white",ec="none",pad=1.5,alpha=.85))
    ax = grid[0,2]
    ax.set_title("3   7초 전선의 오차와 잔차")
    ax.set_axis_off()
    with np.load(OUT / "maps.npz") as maps:
        for j,(k,label) in enumerate([("err","오차"),("r","잔차")]):
            im = mapview(ax.inset_axes([j*.507, .12, .478, .91]), maps, "hybrid", k, compact=True)
            unit = " mm" if k=="err" else ""
            ax.text(.24+j*.507,-.025,f"{label} 0–{im.norm.vmax:.2f}{unit}",transform=ax.transAxes,
                    ha="center",va="center",fontsize=11.9)
    ax = grid[1,0]
    df = table("time",group="hybrid")
    marks(ax)
    line(ax,df,"rel_pct",BLUE,"강형 PDE" if explicit_path else "Hybrid","time_s")
    line(ax,df,"frozen_pct",RED,"7초 고정","time_s",ls="--")
    ax.set_title("4   시간별 상대오차 (%)")
    ax.set(ylim=(15,58),yticks=[20,35,50],xticks=[0,2,4,7,10],xticklabels=["0","2","4","7","10초"])
    ax.legend(loc="upper left",borderaxespad=.2)
    ax = grid[1,1]
    df = table("profile",group="hybrid").query("step == 30000")
    ax.plot(df.x_mm, df.fvm_mm_mean, color=INK, ls="--",label="FVM")
    line(ax,df,"pred_mm",BLUE,"강형 PDE" if explicit_path else "Hybrid","x_mm")
    if integral is not None:
        ix=pd.read_csv(integral/"profiles_summary.csv").query("group=='box' and time_s==7")
        ax.plot(ix.x_mm,ix.pred_mm,color=TEAL,label="적분형 PDE" if explicit_path else "Integral",lw=2.1)
    ax.set(xlim=(100,150),xticks=[100,125,150],xticklabels=["100","125","150 mm"],ylim=(-.43,2.6))
    ax.set_title("5   7초 중앙선 두께 (mm)")
    ax.legend(loc="upper right",borderaxespad=.16)
    ax.grid(axis="y")
    ax = grid[1,2]
    ax.set_title("6   1회 갱신 비용 (ms)")
    if integral is not None:
        tm=pd.read_csv(integral/"cost_summary.csv").set_index("metric")
        cost_labels=["Data","+ IC·BC","+ 강형 PDE","+ 적분형 PDE"] if explicit_path else ["Data","+ IC·BC","Strong","Integral"]
        offset=14.5 if explicit_path else 10
        for i,(key,label,c) in enumerate(zip(["data","conditions","hybrid","box"],cost_labels,[GREY,GOLD,BLUE,TEAL])):
            v,sd=tm.loc[key+"_ms",["mean","sd"]]
            y=3-i
            ax.text(0,y,label,va="center",fontsize=12.5)
            ax.barh(y,v,left=offset,height=.55,color=c,xerr=sd,error_kw=dict(ecolor=INK,capsize=3,lw=1))
            ax.text(v+sd+offset+.8,y,f"{v:.1f}",va="center",fontsize=12.4)
        ax.set(xlim=(0,offset+29),ylim=(-.5,3.5))
        ax.set_axis_off()
        fig.savefig(explicit_path or integral/"c_integral.png",dpi=250,bbox_inches="tight",pad_inches=.09,
                    metadata={"Description":"OpenAI Codex assisted with the 10% comparison."})
        plt.close(fig)
        return
    t = table("update").set_index("metric").loc[COST]
    for i,(v,sd,label,c) in enumerate(zip(t["mean"],t["sd"],["데이터","+ IC·BC","+ 값 504점","+ 강형 504점"],[GREY,TEAL,GOLD,BLUE])):
        y = 3-i
        ax.text(0,y,label,va="center",fontsize=12.4)
        ax.barh(y,v,left=14.5,height=.54,color=c,xerr=sd,error_kw=dict(ecolor=INK,capsize=3,lw=1))
        ax.text(v+sd+15.3,y,f"{v:.1f}",va="center",fontsize=12.3)
    ax.set(xlim=(0,45),ylim=(-.5,3.5))
    ax.set_axis_off()
    finish(fig,"summary")


def spectral():
    theme(11.5)
    fig = plt.figure(figsize=(15.4,7.7))
    fig.subplots_adjust(left=.055,right=.972,top=.91,bottom=.13,hspace=.36)
    a,b = fig.add_gridspec(2,1,height_ratios=[1,1.1])
    gallery = a.subgridspec(1,6,width_ratios=[1]*5+[.055],wspace=.15)
    with np.load(OUT / "snapshots.npz") as z:
        limits = Normalize(-.5,2.5)
        for j, step in enumerate([500,3000,10000,30000,"FVM"]):
            ax=fig.add_subplot(gallery[j])
            frame=z["ref" if j==4 else f"hybrid_17_{step}"]
            im=ax.imshow(frame*MM,extent=(0,200,0,200),origin="lower",norm=limits,cmap="viridis")
            ax.set_title("FVM" if j==4 else f"{step:,}회")
            ax.set(xticks=[],yticks=[])
        fig.colorbar(im,cax=fig.add_subplot(gallery[-1]),label="두께 (mm)",extend="both")
    panels=b.subgridspec(1,3,wspace=.25)
    a,b,c=[fig.add_subplot(panels[i]) for i in range(3)]
    df=table("spectra",group="hybrid")
    for (key,label,col),name in zip(BANDS,["k < 4","4 ≤ k < 10","10 ≤ k"]):
        f=df[df.band==key]
        line(a,f,"rel_pct",col,name)
        line(b,f,"fitted_norm_ratio",col,name)
    steps(a,"대역별 상대오차", "%")
    a.legend(loc="center left",bbox_to_anchor=(.1,.5))
    b.axhline(1,color=INK,ls=":",lw=1.6)
    steps(b,"대역별 두께장 크기", "예측 노름 / FVM 노름")
    b.set(ylim=(0,1.13))
    f=df[df.step==30000]
    x=np.arange(3)
    for i,(k,name,col) in enumerate([("ref_energy_pct","FVM 제곱합",GREY),("sse_pct","오차 제곱합",RED)]):
        bars=c.bar(x+(i-.5)*.34,f[k+"_mean"],.34,label=name,color=col,yerr=f[k+"_std"],capsize=3)
        c.bar_label(bars,fmt="%.1f",padding=4)
    c.set(xticks=x,xticklabels=["저","중","고"],ylabel="비중 (%)",ylim=(0,105))
    c.set_title("최종 대역별 기여율")
    c.legend(loc="upper right")
    c.grid(axis="y")
    fig.text(.055,.965,"Hybrid 10%    |    7초 예측의 변화 (시드 17)",fontsize=16,weight="bold")
    finish(fig,"spectral","아래 세 그림은 1초부터 7초까지 정수 시각의 공간 FFT를 합산한 결과다. k는 영역 한 변당 주기 수의 반지름이다. 선과 띠, 막대와 오차선은 세 시드 평균과 표본 표준편차다.")


def gradients():
    theme(11)
    fig, grid=plt.subplots(2,3,figsize=(15.5,8))
    fig.subplots_adjust(left=.055,right=.99,top=.91,bottom=.127,wspace=.24,hspace=.46)
    log, fixed, raw = table("loss_logged"),table("gradient_fixed"),table("gradient_fixed",False)
    for ax,df,prefix,title in zip(grid[0],[log,log,fixed],["","grad_","g_"],
        ["학습 중 항별 손실", "학습 중 기울기 노름", "고정 좌표의 기울기 노름"]):
        for k,c in TERMS.items():
            col=prefix+k
            line(ax,df.dropna(subset=[col+"_mean"]),col,c,k.upper(),shade=False,lw=1.35)
        steps(ax,title)
        ax.set_yscale("log")
        ax.legend(ncol=2,loc="lower left",frameon=True,facecolor="white",framealpha=.86)
    ax,b,c=grid[1]
    for seed,df in raw.groupby("seed"):
        ax.scatter(df.step/1000,df.cos_data_pde,s=12,color=BLUE,alpha=.35)
    line(ax,fixed,"cos_data_pde",BLUE,"데이터와 PDE",shade=False,lw=1.5)
    line(b,fixed,"cos_data_total",TEAL,"데이터와 합",shade=False)
    line(b,fixed,"cos_pde_total",RED,"PDE와 합",shade=False)
    for a,title in [(ax,"데이터와 PDE의 방향"),(b,"전체 기울기와의 방향")]:
        steps(a,title,"코사인")
        a.set(ylim=(-1.04,1.08))
        a.axhline(0,color=GREY,ls=":",lw=1)
        a.axvline(15,color=GREY,ls="--",lw=1)
    b.legend(loc="lower left",ncol=2)
    for n,(seed,df) in enumerate(raw.groupby("seed")):
        c.scatter(df.pde_to_data,df.cos_data_pde,c=[BLUE,RED,TEAL][n],s=22,alpha=.67,label=seed)
    c.axvline(1,color=GREY,ls=":",lw=1.5)
    c.axhline(0,color=GREY,ls="--",lw=1.3)
    c.set(xscale="log",xlabel="PDE / 데이터 기울기 노름 비",ylabel="코사인",ylim=(-1.06,1.1))
    c.set_title("크기가 비슷해도 상충하는가")
    c.legend(title="시드",loc="lower left")
    fig.text(.055,.97,"Hybrid 10%    |    항별 규모와 기울기 방향",fontsize=16,weight="bold")
    finish(fig,"competition","위 왼쪽과 가운데는 갱신 직전 미니배치의 세 시드 평균이다. 나머지는 매 500회 갱신 직후 같은 가중치에 고정 좌표를 적용했다. 점은 개별 시드, 선은 세 시드 평균이다.")


def location():
    theme(11)
    fig = plt.figure(figsize=(14.5,7.65))
    gs=fig.add_gridspec(2,5,width_ratios=[1,1,1,.14,1.42],left=.06,right=.99,bottom=.126,
                        top=.89,wspace=.26,hspace=.39)
    groups=["hybrid","mlp","physics"]
    with np.load(OUT / "maps.npz") as maps:
        for row,(key,unit) in enumerate([("err","절대오차 (mm)"),("r","무차원 잔차 절댓값")]):
            vmax=max(meanmap(maps,g,key).max() for g in groups)
            for j,group in enumerate(groups):
                ax=fig.add_subplot(gs[row,j])
                im=mapview(ax,maps,group,key,vmax=vmax)
                if row==0:
                    ax.set_title(LABELS[group])
                if j==0:
                    ax.set_ylabel(unit+"\n"+"y (mm)")
                else:
                    ax.set_ylabel("")
                if j==2:
                    fig.colorbar(im,ax=ax,pad=.03,fraction=.055)
    a,b=[fig.add_subplot(gs[i,4]) for i in range(2)]
    q=table("region",group="hybrid")
    f=q[q.period=="7s"].set_index("region").loc[["wet_interior","front","dry_exterior"]]
    x=np.arange(3)
    for i,(k,label,col) in enumerate([("area_pct","면적",GREY),("sse_pct","오차²",BLUE),
                                       ("residual_sq_pct","잔차²",RED)]):
        a.bar(x+(i-1)*.25,f[k+"_mean"],.25,label=label,color=col,
              yerr=f[k+"_std"],capsize=2)
    a.set(xticks=x,xticklabels=["젖은 내부","경계 띠","마른 외부"],ylabel="비중 (%)",ylim=(0,110))
    a.legend(ncol=3,loc="upper left")
    a.grid(axis="y")
    a.set_title("Hybrid의 겹치지 않는 세 영역")
    for group in GROUPS:
        t=table("residual",False,group).query("period == '7s'")
        b.scatter(t.residual_rms,t.rmse_mm,color=PALETTE[group],s=51,label=LABELS[group])
    b.legend(loc="upper right",fontsize=9)
    b.set(xlabel="무차원 잔차 RMS",ylabel="두께 RMSE (mm)")
    b.set_title("작은 잔차가 작은 오차를 뜻하는가")
    b.grid()
    fig.text(.056,.962,"7초 전선 부근    |    세 시드의 절댓값 평균과 FVM 경계",fontsize=16,weight="bold")
    finish(fig,"region","청록색 선은 FVM의 0.08 mm 등두께선이다. 경계 띠는 3×3 이웃 안에 젖은 셀과 마른 셀이 모두 있는 셀이다. 행별 색 눈금은 세 모델에 공통이다. 오른쪽 아래 점은 개별 시드다.")


def time_check():
    theme(11)
    fig, grid=plt.subplots(2,2,figsize=(13.6,8.4))
    fig.subplots_adjust(left=.076,right=.99,top=.9,bottom=.124,wspace=.19,hspace=.44)
    a,b,c,e=grid.flat
    t=table("time")
    for g in GROUPS:
        f=t[t.group==g]
        for ax,key in [(a,"rel_pct"), (b,"rmse_mm")]:
            line(ax,f,key,PALETTE[g],LABELS[g],"time_s")
    for ax in (a,b,c):
        marks(ax)
        ax.set_xlabel("물리 시간 (초)")
    a.set(ylabel="상대오차 (%)",ylim=(13,80))
    a.set_title("FVM 대비 상대 L2 오차")
    a.legend(ncol=2,loc="upper left")
    b.set(ylabel="RMSE (mm)",ylim=(.065,.42))
    b.set_title("분모 변화에 영향을 받지 않는 오차")
    h=t[t.group=="hybrid"]
    line(c,h,"rel_pct",BLUE,"Hybrid","time_s")
    line(c,h,"frozen_pct",RED,"자기 7초 예측 고정","time_s",ls="--")
    c.set(ylabel="상대오차 (%)",ylim=(12,58))
    c.set_title("Hybrid는 7초 이후 상태 고정보다 나은가")
    c.legend(loc="upper left")
    f=table("time_period").query("period=='future'").set_index("group").loc[list(GROUPS)]
    x=np.arange(len(f))
    for i,(key,lab,col) in enumerate([("rel_pct","시간 입력",BLUE),("frozen_pct","자기 7초 고정",RED)]):
        bars=e.bar(x+(i-.5)*.35,f[key+"_mean"],.35,label=lab,color=col,yerr=f[key+"_std"],capsize=3)
        e.bar_label(bars,fmt="%.1f",padding=4,fontsize=10)
    e.grid(axis="y")
    e.set(ylim=(0,61), xticks=x,xticklabels=[LABELS[g] for g in f.index],ylabel="상대오차 (%)")
    e.set_title("미래 60장 전체의 상대 L2 오차")
    e.legend(loc="upper left",ncol=2)
    fig.text(.07,.965,"시간별 검증    |    정답 두께장의 크기 변화와 외삽 구간을 구분",fontsize=16,weight="bold")
    finish(fig,"time","각 시각은 96×96 전체 격자다. 옅은 주황색은 7초 이후다. 시드마다 시공간 제곱합을 먼저 계산한 뒤 세 시드의 평균과 표본 표준편차를 그렸다.")


def shape():
    theme(11)
    fig, grid=plt.subplots(2,2,figsize=(13.2,8))
    fig.subplots_adjust(left=.075,right=.995,top=.899,bottom=.125,wspace=.22,hspace=.42)
    a,b,c,e=grid.flat
    data=table("profile").query("step == 30000")
    f=data[data.group=="hybrid"]
    a.plot(f.x_mm,f.fvm_mm_mean,color=INK,ls="--",label="FVM")
    for group in ("hybrid","mlp","physics"):
        line(a,data[data.group==group],"pred_mm",PALETTE[group],LABELS[group],"x_mm")
    a.axhline(0,color=GREY,ls=":",lw=1)
    a.set(xlim=(93,158),xlabel="하류 위치 x (mm)",ylabel="막 두께 (mm)")
    a.set_title("3만 회 갱신 후의 중앙선 단면")
    a.legend(loc="upper right")
    a.grid(axis="y")
    f=table("front",group="hybrid")
    for ax,key,title,units in [(b,"width_mm","최고 두께 80%에서 20%까지의 폭","폭 (mm)"),
                              (c,"slope","하류 방향 최대 하강 기울기","두께 감소량 / 거리 (mm/mm)")]:
        line(ax,f,key,BLUE,"Hybrid")
        ax.axhline(f["fvm_"+key+"_mean"].iloc[0],ls="--",color=INK,label="FVM")
        steps(ax,title,units)
        ax.legend(loc="upper right" if ax==b else "center right")
    g=table("front",False,group="hybrid")
    for j,(seed,q) in enumerate(g.groupby("seed")):
        e.plot(q.step/1000,q.x50_shift_mm,color=[BLUE,TEAL,RED][j],lw=1.6,label=seed)
    e.axhline(0,ls="--",color=INK)
    steps(e,"최고 두께의 50% 하강 지점","예측 − FVM (mm)")
    e.legend(ncol=3,loc="lower right")
    fig.text(.068,.962,"7초 중앙선    |    전선의 위치와 폭을 따로 측정",fontsize=16,weight="bold")
    finish(fig,"front","y = 100 mm 양옆 두 행의 평균이다. 각 단면의 자체 최고 두께를 기준으로 하류 첫 교차를 선형 보간했다. 위치 대리값은 HW1의 0.08 mm 최전단과 다르다.")


def cost():
    theme(11)
    fig, grid=plt.subplots(1,3,figsize=(15,4.7))
    fig.subplots_adjust(left=.06,right=.99,top=.82,bottom=.22,wspace=.26)
    for ax,name,title in zip(grid,["update","benchmark","timing_logged"],
                         ["같은 입력의 동결 갱신","순전파와 역전파만 측정","원래 학습 기록의 갱신"]):
        if name=="timing_logged":
            f=table(name).set_index("group").loc[["mlp","conditions","hybrid"]]
            means,sd=f.median_ms_mean,f.median_ms_std
            labels=["데이터","+ IC·BC","강형"]
            colors=[GREY,TEAL,BLUE]
        else:
            f=table(name).set_index("metric").loc[COST]
            means,sd=f["mean"],f["sd"]
            labels=["데이터","+ IC·BC","값 추가","강형"]
            colors=[GREY,TEAL,GOLD,BLUE]
        bars=ax.bar(labels,means,color=colors,width=.64,yerr=sd,capsize=4)
        ax.bar_label(bars,fmt="%.2f",padding=5)
        ax.set_ylim(0,max(means)*1.26)
        ax.set_ylabel("시간 (ms)")
        ax.set_title(title)
        ax.grid(axis="y")
    fig.text(.055,.95,"미분 비용    |    같은 504개 좌표의 값 평가와 강형 잔차 평가",fontsize=16,weight="bold")
    finish(fig,"cost","앞 두 패널은 동결된 Hybrid 가중치로 무작위 순서에서 각 60회 측정했다. 값 추가와 강형 모두 데이터 및 IC·BC를 포함한다. 오른쪽은 다른 시점에 기록된 실제 갱신이다.\n시드별 중앙값의 평균과 표본 표준편차다. CPU 1스레드 기준이며 검증과 저장을 제외했다. 원래 기록과 통제 실험의 절대값은 동시 작업량에 따라 달라진다.")


if __name__ == "__main__":
    export_controls()
    for draw in (summary, spectral, gradients, location, time_check, shape, cost):
        draw()
