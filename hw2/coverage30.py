"""Count wet/front observations without using target values for training selection.
OpenAI Codex helped implement these retrospective checks and figures.
"""
import numpy as np
import pandas as pd
import design as d
from figures import plt, INK, BLUE, RUST, SOFT
from study_figures import style, line, C, TEAL, PURPLE

R=d.OUT/"study30"/"results"
with np.load(d.OUT/"reference.npz") as z:
    data=dict(z)
wet=data["frames"][(d.TRAIN_FRAMES,)]>=d.WET
bits=[np.roll(wet,(dy,dx),axis=(-2,-1)) for dx in (-1,0,1) for dy in (-1,0,1)]
front=np.logical_or.reduce(bits)&~np.logical_and.reduce(bits)
rows=[]
for i,seed in enumerate(d.SEEDS):
    for p in d.FRACTIONS:
        idx=data["train_order"][i,:,:p*4]
        row=dict(seed=seed,percent=p)
        for kind,region in (("wet",wet),("front",front)):
            used=np.take_along_axis(region.reshape(140,-1),idx,axis=1)
            row[kind+"_n"]=used.sum()
            row[kind+"_empty"]=(~used.any(1)).sum()
            row[kind+"_pct"]=100*used.mean()
        rows.append(row)
raw=pd.DataFrame(rows)
raw.to_csv(R/"coverage.csv",index=False)
stats=raw.groupby("percent")[list(raw)[2:]].agg(["mean","std"])
stats.columns=["_".join(k) for k in stats.columns]
stats.reset_index().to_csv(R/"coverage_summary.csv",index=False)
print(stats[["wet_n_mean","wet_empty_mean","front_empty_mean"]])
fig,axes=plt.subplots(1,3,figsize=(12.8,4.45))
fig.subplots_adjust(left=.057,right=.98,wspace=.26,top=.72,bottom=.22)
fig.text(.03,.9,"표본의 공간 분포와 학습 후반 검증 오차",color=INK,weight="bold",size=16)
ax=axes[0]
for kind,label,color in (("wet","액막",BLUE),("front","전선 띠",RUST)):
    for i,s in enumerate(d.SEEDS):
        g=raw[raw.seed==s]
        ax.plot(g.percent,g[kind+"_empty"],color=color,lw=.85,alpha=.5,marker=".",label=label if i==0 else None)
ax.set_xscale("log")
ax.set(xticks=d.FRACTIONS,xticklabels=[str(k)+"%" for k in d.FRACTIONS],yticks=np.arange(0,141,35))
style(ax,"시각 수","학습점 비율")
ax.legend(frameon=False)
ax.set_title("해당 영역에 관측이 없는 시각",loc="left",weight="bold")
hist=pd.read_csv(R/"learning_summary.csv")
for i,(group,label) in enumerate([("mlp","Data"),("hybrid","Hybrid")]):
    ax=axes[i+1]
    for p,color in zip(d.FRACTIONS,C):
        sel=hist[(hist.group==group)&(hist.percent==p)&(hist.step>=20000)]
        line(ax,sel.step/1000,sel.val_pct,sel.val_pct_sd,color,f"{p}%",False)
    style(ax,"검증 오차 (%)","갱신 횟수 (천 회)")
    ax.set_title(label,loc="left",weight="bold")
    ax.set(xlim=(20,30))
fig.legend(*axes[1].get_legend_handles_labels(),ncol=5,frameon=False,loc="upper right",bbox_to_anchor=(.992,.993))
fig.text(.04,.025,"왼쪽은 140개 관측 시각에서 시드별로 집계했습니다. 액막은 0.08 mm 이상, 전선은 3×3 혼합 띠입니다. 오른쪽 두 패널은 세 시드 평균이며 세로축 범위가 다릅니다.",color=SOFT,fontsize=9.5)
fig.savefig(R/"coverage.png",facecolor="white",dpi=160)
plt.close(fig)

all_rows=pd.read_csv(R/"learning.csv")
assert len(all_rows)==39*300
for field in ("data","ic","bc","pde","val_pct"):
    assert all_rows[field].dropna().gt(0).all()
fig,axes=plt.subplots(2,3,figsize=(13.2,7.4))
fig.subplots_adjust(left=.064,right=.98,top=.835,bottom=.13,wspace=.25,hspace=.48)
fig.text(.032,.93,"손실 항별 추이와 검증 오차",color=INK,weight="bold",size=16)
for ax,(g,title) in zip(axes.ravel()[:5],[("mlp","Data"),("conditions","Data + IC/BC"),("physics","Physics only"),("hybrid","Hybrid"),("improved","Adaptive")]):
    h=all_rows[(all_rows.group==g)&(all_rows.percent==(0 if g=="physics" else 10))]
    for name,color in zip(["data","ic","bc","pde"],[BLUE,PURPLE,TEAL,RUST]):
        if h[name].isna().all(): continue
        sm=h.groupby("step")[name].mean()
        ax.plot(sm.index/1000,sm.rolling(10,min_periods=1).mean(),color=color,lw=1.65,label=name.upper())
    ax.set(yscale="log",xlim=(0,30))
    style(ax,"항별 MSE","갱신 횟수 (천 회)")
    ax.set_title(title,loc="left",weight="bold")
    v=h.groupby("step").val_pct.mean()
    axes[1,2].plot(v.index/1000,v,lw=1.5,label=title)
axes[1,2].set(ylim=(15,100),xlim=(0,30))
axes[1,2].set_title("전체 검증점",loc="left",weight="bold")
axes[1,2].legend(fontsize=8,frameon=False)
style(axes[1,2],"상대 오차 (%)","갱신 횟수 (천 회)")
fig.legend(*axes[1,0].get_legend_handles_labels(),ncol=4,frameon=False,loc="upper right",bbox_to_anchor=(.986,.985))
fig.text(.043,.028,"관측을 쓴 모델은 10% 조건입니다. 계수를 곱하기 전 각 항의 미니배치 손실은 세 시드 평균의 직전 10개 기록 이동평균입니다. 검증 곡선은 세 시드 평균입니다.",color=SOFT,fontsize=10)
fig.savefig(R/"losses.png",facecolor="white",dpi=170)
