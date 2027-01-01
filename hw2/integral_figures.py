"""Plots for the new vs previous 10% protocols. No training or model selection.
OpenAI Codex assisted with code, graphics and verification.
"""
import numpy as np
import pandas as pd
import json
from matplotlib.lines import Line2D
from figures import plt, INK, SOFT
from design import OUT,WET

B=OUT/"study30"
D=B/"integral"
groups=["hybrid","improved","box"]
labels=["Strong","Adaptive","Integral"]
cols=["#2b568b","#9264a6","#00826d"]
steel="#8398a6"
rust="#c35835"
def read(name):
    return pd.read_csv(D/(name+".csv"))
def setup(ax):
    ax.set_axisbelow(True)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bdcdd6")
    ax.tick_params(length=0,labelsize=9.5,pad=6)
    ax.grid(axis="y",lw=.65,color="#dce5e9")
def top(fig,title,sub,ref=False):
    fig.text(.041,.924,title,color=INK,fontsize=17.5,weight="bold")
    fig.text(.041,.865,sub,color=SOFT,fontsize=10.5)
    handles=[Line2D([],[],lw=2.6,color=c,label=l) for c,l in zip(cols,labels)]
    if ref:handles.insert(0,Line2D([],[],lw=1.65,ls="--",color=INK,label="FVM"))
    fig.legend(handles=handles,loc="upper right",bbox_to_anchor=(.977,.982),frameon=False,ncol=len(handles),
               fontsize=10,handlelength=1.8,columnspacing=1.25)
def export(fig,name,note):
    fig.text(.04,.027,note,color=SOFT,fontsize=9.4)
    fig.text(.973,.027,"AI 활용  ·  OpenAI Codex",color=SOFT,ha="right",size=8.7)
    fig.savefig(D/(name+".png"),dpi=145,facecolor="white")
    plt.close(fig)
def line(ax,t,x,y,c,spread=True):
    ax.plot(t,x[y],lw=1.95,color=c)
    if spread:ax.fill_between(t,x[y]-x[y+"_sd"],x[y]+x[y+"_sd"],color=c,alpha=.12,linewidth=0)
def get(name):
    return read(name).set_index("group").loc[groups].reset_index()

def overview():
    fig,axes=plt.subplots(2,4,figsize=(13.9,7.25))
    fig.subplots_adjust(left=.061,right=.983,top=.762,bottom=.143,hspace=.54,wspace=.32)
    top(fig,"잔차를 바꾸면 무엇이 달라질까?","10% 관측  ·  세 시드의 마지막 30,000회 모형  ·  점과 오차 막대는 평균 ± 표본 표준편차, 작은 점은 각 시드입니다.")
    f=get("summary"); raw=read("by_seed")
    fields=[("interp_pct","보간 오차 (%)"),("future_pct","외삽 오차 (%)"),("abs_x50_mm","7초 위치 오차 (mm)"),("width_mm","7초 전선 폭 (mm)"),
            ("wet_rmse_mm","미래 액막 RMSE (mm)"),("dry_rmse_mm","미래 마른 곳 RMSE (mm)"),("volume_max_pct","최대 총량 오차 (%)"),("timing","CPU 갱신당 시간 (ms)")]
    for ax,(key,title) in zip(axes.flat,fields):
        setup(ax)
        ax.set_title(title,loc="left",pad=9,size=11.8,weight="bold")
        if key=="width_mm":
            ax.axhline(f.ref_width_mm.iloc[0],ls="--",color=INK,lw=1.2)
            ax.text(.01,f.ref_width_mm.iloc[0]," FVM",fontsize=8.5,color=INK,va="bottom")
        for j,(g,c) in enumerate(zip(groups,cols)):
            vals=raw[raw.group==g][key].values if key!="timing" else read("cost_seed")[g+"_ms"].values
            m,s=vals.mean(),vals.std(ddof=1)
            ax.scatter(j+np.array([-.135,0,.135]),vals,color=c,alpha=.48,s=20,lw=0,zorder=3)
            ax.errorbar(j,m,yerr=s,fmt='o',color=c,ms=7,capsize=5,lw=1.5,zorder=4)
            ax.annotate(f"{m:.3f}" if m<1 else f"{m:.2f}",(j,max(m+s,vals.max())),xytext=(0,6),textcoords="offset points",fontsize=9,ha="center",weight="bold",color=c)
        ax.set_xticks([0,1,2],labels,fontsize=8.3)
        ax.set_xlim(-.38,2.38)
        lo,hi=ax.get_ylim()
        ax.set_ylim(min(0,lo) if key in ("width_mm","timing","abs_x50_mm","volume_max_pct") else max(0,lo-.09*(hi-lo)),hi+.25*(hi-lo))
    export(fig,"comparison","전선은 중앙 단면 정점의 하류 50% 위치와 80→20% 폭입니다. 총량은 초기 FVM 대비 최대 절댓값이며, 시간은 같은 모델에서 측정한 통제 실험입니다.")

def profiles():
    f=read("profiles_summary")
    t=read("track_summary")
    fig,axes=plt.subplots(2,2,figsize=(13.5,7.7))
    fig.subplots_adjust(left=.073,right=.978,top=.773,bottom=.132,hspace=.55,wspace=.22)
    top(fig,"전선의 위치, 폭과 두께","중앙 단면 y = 100 mm  ·  실선은 세 시드 평균, 음영은 표본 표준편차입니다.  ·  아래 그래프의 주황색 배경은 외삽 구간입니다.",True)
    for ax,k in zip(axes[0],(7,10)):
        setup(ax);ax.set_title(f"{k}초 중앙 단면 (mm)",loc="left",weight="bold",fontsize=12)
        for group,c in zip(groups,cols):
            u=f[(f.group==group)&(f.time_s==k)]
            line(ax,u.x_mm,u,"pred_mm",c)
        ax.plot(u.x_mm,u.ref_mm,color=INK,ls="--",lw=1.7)
        ax.axhline(.08,color=steel,lw=.8,ls=":")
        ax.set(xlim=(45,174),xlabel="하류 위치 x (mm)")
    for ax,key,title in zip(axes[1],["x50_mm","width_mm"],["하류 절반 높이 위치 (mm)","전선 폭 (mm)"]):
        setup(ax);ax.set_title(title,loc="left",weight="bold",fontsize=12)
        ax.axvspan(7,10,color="#fff1e8",zorder=-1)
        for group,c in zip(groups,cols):
            u=t[t.group==group]
            line(ax,u.time_s,u,key,c)
        ax.plot(u.time_s,u["ref_"+key],ls="--",color=INK,lw=1.7)
        ax.set(xlim=(0,10),xticks=[0,2,4,6,7,8,10],xlabel="시간 (초)")
    export(fig,"front","위치는 각 단면 최대 두께의 50%를 처음 하향 통과한 지점입니다. 폭은 80%와 20% 교차점의 간격입니다. 위쪽 점선 중 가는 수평선은 0.08 mm입니다.")

def evolution():
    t=read("track_summary")
    fig,axes=plt.subplots(2,2,figsize=(13.5,7.3))
    fig.subplots_adjust(left=.07,right=.98,top=.765,bottom=.134,wspace=.19,hspace=.5)
    top(fig,"전역 보존과 음수 두께","시드별 계산 후 평균 ± 표본 표준편차  ·  0.05초마다 전체 격자에서 평가  ·  주황색 배경은 7초 이후입니다.")
    for ax,key,title in zip(axes.flat,["rel_pct","volume_signed_pct","neg_mass_pct","pos_mass_pct"],
                         ["전체 격자 상대 L₂ (%)","초기 FVM 대비 부호 있는 총량 편차 (%)","음수 두께의 절대 적분량 (%)","양수 부분만 적분한 총량 (%)"]):
        setup(ax);ax.set_title(title,loc="left",weight="bold",fontsize=12)
        ax.axvspan(7,10,color="#fff1e8",zorder=-1)
        for group,c in zip(groups,cols):
            u=t[t.group==group]
            line(ax,u.time_s,u,key,c)
        if key in ("pos_mass_pct","volume_signed_pct"): ax.axhline(100 if key=="pos_mass_pct" else 0,color=INK,lw=1,ls="--")
        ax.set(xlim=(0,10),xticks=[0,2,4,6,7,8,10],xlabel="시간 (초)")
    export(fig,"mass","총량과 음수 적분량의 분모는 모두 초기 FVM 부피입니다. 양수 부분은 상쇄를 점검하는 진단이며, 모델 오차에는 자르지 않은 원본을 사용했습니다.")

def curves():
    box=pd.concat([read("probe_s"+str(s)) for s in (17,29,43)],ignore_index=True)
    box.to_csv(D/"probe_by_seed.csv",index=False)
    metrics=["data","pde","ic","bc","g_data","g_pde","g_ic","g_bc","cos_data_pde","cos_data_total"]
    frames=[]
    for g,k in zip(groups,("gradient_fixed","improved_gradient_fixed","")):
        v=pd.read_csv(B/"diagnosis"/(k+".csv")) if k else box
        assert len(v)==180
        frames.append(v[["step","seed"]+metrics].assign(group=g))
    frame=pd.concat(frames,ignore_index=True)
    frame.to_csv(D/"fixed_by_seed.csv",index=False)
    sums=frame.groupby(["group","step"])[metrics].agg(["mean","std"])
    sums.columns=["_".join(k) for k in sums.columns]
    sums.reset_index().to_csv(D/"fixed_summary.csv",index=False)
    late=frame[frame.step>15000]
    phases=late.groupby(["group","seed"]).agg(negative=("cos_data_pde",lambda x:int((x<0).sum())),median_cos=("cos_data_pde","median"),g_data=("g_data","median"),g_pde=("g_pde","median")).reset_index()
    phases.to_csv(D/"late_by_seed.csv",index=False)
    print(phases.groupby("group").negative.sum())
    hist=read("history_summary")
    fig,axes=plt.subplots(2,3,figsize=(14.2,7.45))
    fig.subplots_adjust(left=.065,right=.978,top=.777,bottom=.145,hspace=.52,wspace=.25)
    top(fig,"세 학습법의 수렴 과정","각 항의 계수를 곱하기 전 손실입니다.  ·  PDE는 서로 다른 학습 목적이므로 대소만으로 모델을 평가할 수 없습니다.")
    for ax,key,title in zip(axes.flat,["data","ic","bc","pde","val_pct","cos_data_pde"],
          ["Data MSE","IC MSE","BC MSE","PDE MSE","검증 상대 L₂ (%)","Data와 잔차 기울기 코사인"]):
        setup(ax);ax.set_title(title,loc="left",weight="bold",fontsize=12)
        for g,c in zip(groups,cols):
            if key=="cos_data_pde":
                v=frame[frame.group==g].groupby("step")[key].mean()
                ax.plot(v.index/1000,v.rolling(4,min_periods=1).mean(),lw=1.8,color=c)
            else:
                u=hist[hist.group==g]
                v=u[key] if key=="val_pct" else u[key].rolling(10,min_periods=1).mean()
                ax.plot(u.step/1000,v,lw=1.8,color=c)
        if key=="cos_data_pde":
            ax.axhline(0,color=steel,ls="--",lw=.9)
            ax.set_ylim(-1,1)
        elif key!="val_pct":ax.set_yscale("log")
        ax.set(xlim=(0,30),xticks=range(0,31,5),xlabel="갱신 (천 회)")
    export(fig,"learning","미니배치 손실은 최근 10개 기록, 고정점 코사인은 최근 4개 기록을 이동평균했습니다. 검증은 각 시점의 시드 평균입니다.")

def maps():
    items=json.loads((B/"manifest.json").read_text())+json.loads((D/"manifest.json").read_text())
    with np.load(DATA/"reference.npz") as f:h=f["frames"][[140,200]]*4
    err={}
    for g in groups:
        fields=[]
        for it in items:
            if it["group"]!=g or it["percent"]!=10:continue
            from pathlib import Path
            with np.load(Path(it["path"])/"prediction.npz") as f:
                fields.append(f["frames"][[140,200]]*4)
        assert len(fields)==3
        err[g]=np.sqrt(np.mean((np.stack(fields)-h)**2,axis=0))
    fig,axes=plt.subplots(2,3,figsize=(12.2,8.5))
    fig.subplots_adjust(left=.073,right=.91,top=.807,bottom=.116,hspace=.24,wspace=.06)
    fig.text(.043,.93,"전선과 마른 영역에 남은 오차",fontsize=18,weight="bold",color=INK)
    fig.text(.043,.874,"세 시드의 격자별 두께 RMSE (mm)   ·   하늘색 선은 수치해의 0.08 mm 등고선입니다.",fontsize=11,color=SOFT)
    axis=(np.arange(96)+.5)*200/96
    for j,g in enumerate(groups):
        for k in [0,1]:
            ax=axes[k,j]
            im=ax.imshow(err[g][k],origin="lower",extent=(0,200,0,200),cmap="magma",vmin=0,vmax=.6)
            ax.contour(axis,axis,h[k],levels=[.08],colors=["#35eeed"],linewidths=.9)
            if k==0:ax.set_title(labels[j],weight="bold",fontsize=12,pad=7)
            if k==1:ax.set_xlabel("x (mm)")
            if j==0:ax.set_ylabel(("7초" if not k else "10초")+"   /   y (mm)")
            ax.set(xticks=[0,50,100,150,200],yticks=[0,50,100,150,200])
            ax.tick_params(length=0,labelsize=8,labelleft=j==0)
    fig.colorbar(im,cax=fig.add_axes([.918,.147,.013,.63]),extend="max")
    export(fig,"spatial","오차 지도에는 모든 모델에 같은 범위를 사용했습니다. 색 막대 상한 0.6 mm 이상은 가장 밝은 색으로 표시했습니다.")

if __name__=="__main__":
    DATA=OUT
    overview()
    profiles()
    evolution()
    maps()
    curves()
    import c30plots
    c30plots.summary(integral=D)
