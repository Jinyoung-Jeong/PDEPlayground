"""Produce paired Part A/B error, convergence, persistence and adaptive-loss figures."""
# AI use: OpenAI Codex assisted with these figures.
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from figures import plt, INK, BLUE, RUST, SOFT
from design import OUT, SEEDS, FRACTIONS

B = OUT / "study30"
C = ["#b34521","#be8127","#008676","#3668a2","#2f3757"]
TEAL = "#008577"
PURPLE = "#765095"
BASES = (("mlp",10,"Data",BLUE),("conditions",10,"Data + IC/BC",PURPLE),
         ("physics",0,"Physics", "#ad6a12"),("hybrid",10,"Hybrid",TEAL),("improved",10,"Adaptive",RUST))


def read(file):
    return pd.read_csv(ROOT/(file+".csv"))


def pick(df,g,p):
    return df[(df.group==g)&(df.percent==p)]


def style(ax,yl="",xl=""):
    ax.spines[["right","top"]].set_visible(False)
    ax.tick_params(length=0,pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#dae4e9",lw=.75)
    if yl: ax.set_ylabel(yl)
    if xl: ax.set_xlabel(xl)


def line(ax,x,m,sd,c,label,shaded=True):
    ax.plot(x,m,color=c,lw=2,label=label)
    if shaded:
        ax.fill_between(np.asarray(x),np.asarray(m)-sd,np.asarray(m)+sd,color=c,lw=0,alpha=.12)


def save(fig,name):
    fig.savefig(ROOT/(name+".png"),dpi=180,facecolor="white")
    plt.close(fig)


def report_a():
    fig,axes=plt.subplots(1,2,figsize=(10,3.68))
    fig.subplots_adjust(left=.068,right=.98,top=.76,bottom=.18,wspace=.23)
    for j,(key,title) in enumerate([("train_pct","학습점"),("val_pct","검증점")]):
        ax=axes[j]
        for pct,c in zip(FRACTIONS,C):
            s=pick(learn,"mlp",pct)
            assert len(s)==300
            line(ax,s.step/1000,s[key],s[key+"_sd"],c,f"{pct}%",False)
        style(ax,"상대 L₂ (%)" if not j else "","학습 횟수 (천 회)")
        ax.set(xticks=[0,5,10,15,20,25,30],xlim=(0,30),ylim=(8,110))
        ax.set_yscale("log")
        ax.set_yticks([10,15,20,30,50,100],labels=[10,15,20,30,50,100])
        ax.minorticks_off()
        ax.set_title(title,loc="left",weight="bold",pad=7)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=5,loc="upper center",frameon=False)
    save(fig,"a_curves")
    fig,axes=plt.subplots(1,2,figsize=(10.1,3.48))
    fig.subplots_adjust(left=.08,right=.986,top=.77,bottom=.20,wspace=.23)
    for j,(labels,title) in enumerate([([("train_pct","학습",BLUE),("val_pct","검증",RUST)],"학습과 검증"),
                                        ([("interp_pct","보간",TEAL),("future_pct","외삽",PURPLE)],"두 시험 구간")]):
        ax=axes[j]
        for key,l,c in labels:
            budgets(ax,"mlp",key,l,c)
        ax.set_title(title,loc="left",pad=18,weight="bold")
        ax.legend(frameon=False,ncol=2,loc="lower right",bbox_to_anchor=(1,1))
        style(ax,"상대 L₂ (%)" if not j else "","학습 데이터 비율")
    save(fig,"a_data")


def budgets(ax,g,key,label,c):
    r=summary[summary.group==g].sort_values("percent")
    if len(r)!=5:
        raise ValueError(f"Need all data budgets for {g}")
    ax.set_xscale("log")
    ax.errorbar(r.percent,r[key],r[key+"_sd"],color=c,marker="o",lw=2,ms=5,capsize=3,label=label)
    ax.set(xticks=FRACTIONS,xlim=(.74,132))
    ax.set_xticklabels([str(k)+"%" for k in FRACTIONS])
    ax.minorticks_off()


def report_b():
    fig,axes=plt.subplots(1,2,figsize=(10,3.4))
    fig.subplots_adjust(left=.074,right=.98,top=.778,bottom=.19,wspace=.22)
    for j,(key,title) in enumerate([("interp_pct","보간"),("future_pct","시간 외삽")]):
        ax=axes[j]
        for group,label,c in [("mlp","Data",BLUE),("hybrid","Hybrid",TEAL)]:
            budgets(ax,group,key,label,c)
        ax.set_title(title,loc="left",pad=12,weight="bold")
        style(ax,"상대 L₂ (%)" if not j else "","학습 데이터 비율")
        ax.legend(frameon=False,ncol=2,loc="lower right",bbox_to_anchor=(1.05,1))
    save(fig,"b_comparison")


def forecast():
    fig,axes=plt.subplots(1,2,figsize=(12.3,5.2))
    fig.subplots_adjust(top=.77,left=.07,right=.985,bottom=.17,wspace=.22)
    fig.text(.035,.905,"7초 이후 시간 좌표를 바꾸면 오차가 얼마나 달라질까?",weight="bold",size=17)
    times=read("time_summary")
    ax=axes[0]
    for g,p,label,c in BASES:
        r=pick(times,g,p)
        if len(r):
            ax.plot(r.time_s,r.full_grid_pct,lw=2,label=label,color=c)
    ax.axvspan(7,10,color="#fcf0e9",zorder=-1)
    ax.axvline(7,c=SOFT,ls="--")
    style(ax,"전체 격자 상대 L₂ (%)","물리 시간 (초)")
    ax.set(xlim=(0,10),xticks=[0,2,4,6,7,8,10])
    ax.set_title("각 시각의 전체 격자",loc="left",weight="bold")
    ax.legend(frameon=False,fontsize=9,ncol=2)
    ax=axes[1]
    available=[]
    for g,p,label,c in BASES:
        r=pick(summary,g,p)
        if not len(r):continue
        k=len(available)
        a,b=r.iloc[0][["future_pct","freeze_pct"]]
        ax.plot([a,b],[k,k],color="#8999a8",lw=2)
        ax.scatter(a,k,c=c,s=60,zorder=3)
        ax.scatter(b,k,edgecolors=INK,facecolors="white",s=60,zorder=3)
        for x,align in [(a,a>b),(b,b>a)]:
            ax.annotate(f"{x:.2f}",(x,k),xytext=(0,10 if align else -17),
                        textcoords="offset points",ha="center",size=9)
        available.append(label)
    ax.set(yticks=range(len(available)),yticklabels=available,ylim=(-.6,len(available)-.4))
    ax.invert_yaxis()
    ax.margins(x=.13)
    style(ax,"","7.05–10초의 상대 L₂ (%)")
    ax.set_title("● 시간별 예측      ○ 자기 7초 예측 고정",loc="left",weight="bold")
    fig.text(.055,.025,"내부 관측을 쓰는 모델은 10% 조건입니다. 같은 모델의 7초 예측을 그대로 유지하는 기준에는 추가 관측이 필요하지 않습니다.",size=10,color=SOFT)
    save(fig,"forecast")


def adaptive():
    path=B/"diagnosis"
    for name in ("gradient_fixed.csv","improved_gradient_fixed.csv"):
        if not (path/name).is_file():return
    g=pd.read_csv(path/"gradient_fixed.csv")
    q=pd.read_csv(path/"improved_gradient_fixed.csv")
    logs=pd.concat([pd.read_csv(B/"runs"/f"improved_p10_t140_s{s}"/"history.csv").assign(seed=s) for s in SEEDS])
    columns=["data","ic","bc","pde"]
    data=[]
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.4))
    fig.subplots_adjust(left=.055,right=.977,top=.729,bottom=.19,wspace=.28)
    fig.text(.035,.914,"10% Hybrid   |   기울기 크기 조절 전후",weight="bold",size=17)
    for k,c in zip(columns,[BLUE,PURPLE,TEAL,RUST]):
        m=logs.groupby("step")["lambda_"+k].agg(["mean","std"])
        line(axes[0],m.index/1000,m["mean"],m["std"],c,k.upper())
    axes[0].set_title("적용 가중치",loc="left",weight="bold")
    axes[0].legend(ncol=2,fontsize=8,frameon=False)
    axes[0].axhline(1,c=SOFT,lw=.8,ls="--")
    for label,frame,c in [("Fixed",g,BLUE),("Adaptive",q,RUST)]:
        merged=frame.merge(logs[["seed","step"]+["lambda_"+k for k in columns]],on=["seed","step"],validate="one_to_one")
        assert len(merged)==180
        comps=np.column_stack([merged["g_"+k]*(merged["lambda_"+k] if label=="Adaptive" else 1) for k in columns])
        merged["ratio"]=comps.max(1)/comps.min(1)
        for seed,row in merged[merged.step>15000].groupby("seed"):
            data.append(dict(group=label,seed=seed,negative=int((row.cos_data_pde<0).sum()),
                             median_cos=row.cos_data_pde.median(),norm_ratio_median=row.ratio.median()))
        for ax,key in zip(axes[1:],("ratio","cos_data_pde")):
            m=merged.groupby("step")[key].agg(["mean","std"])
            line(ax,m.index/1000,m["mean"],m["std"],c,label,False)
            span=merged.groupby("step")[key].agg(["min","max"])
            ax.fill_between(span.index/1000,span["min"],span["max"],color=c,alpha=.12)
    axes[1].set_title("가중 기울기 최대 / 최소",loc="left",weight="bold")
    axes[1].set_yscale("log")
    axes[1].legend(frameon=False,fontsize=8)
    axes[2].set_title("데이터와 PDE 기울기 코사인",loc="left",weight="bold")
    axes[2].axhline(0,c=SOFT,lw=.8,ls="--")
    for ax in axes:style(ax,"","학습 횟수 (천 회)")
    fig.text(.055,.024,"갱신 직후 고정점 기울기에 해당 갱신의 가중치를 곱했습니다. 음영은 왼쪽은 표본 표준편차, 가운데와 오른쪽은 시드별 최솟값부터 최댓값까지입니다.",color=SOFT,size=9.5)
    save(fig,"adaptive")
    pd.DataFrame(data).to_csv(ROOT/"adaptive_check.csv",index=False)
    pd.DataFrame(data).groupby("group")[["negative","median_cos","norm_ratio_median"]].agg(["mean","std"]).to_csv(ROOT/"adaptive_check_summary.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    ROOT=B/("interim" if args.partial else "results")
    learn=read("learning_summary")
    summary=read("summary")
    report_a()
    if (summary.group=="hybrid").sum()==5:report_b()
    forecast()
    if (summary.group=="improved").any():adaptive()
