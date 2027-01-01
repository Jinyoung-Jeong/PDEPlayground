"""Figures for the 10% residual weight sweep. AI use: OpenAI Codex helped with visualization."""
import pandas as pd
import numpy as np
from figures import plt, INK, SOFT, OUT
from matplotlib.lines import Line2D
D=OUT/"study30"/"weights"
A="#126b83";B="#c3542c";N="#495260"
styles=[("strong",A,"o","강형"),("box",B,"s","적분형")]
ticks=["0","0.1","0.25","0.5","1"]
labels=["공통","강형","적분형"]
common="conditions"
def read(s):return pd.read_csv(D/(s+".csv"))
def decor(ax,title,zero=None):
    ax.spines[["top","left","right"]].set_visible(False)
    ax.set_title(title,loc="left",pad=10,fontsize=13.5,weight="bold",color=INK)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,labelsize=10.5,pad=6)
    ax.grid(axis="y",color="#e2e9ee",lw=.85)
    if zero is not None:ax.axhline(zero,color=N,ls="--",lw=1.2)
def options(kind):
    return [common]+[kind+"_w"+str(w) for w in (10,25,50)]+["hybrid" if kind=="strong" else "box"]
def line(ax,tab,key,title,y=None,points=None):
    decor(ax,title,y)
    for i,(kind,col,m,_) in enumerate(styles):
        order=options(kind);t=tab.loc[order]
        x=np.arange(5)+np.array([0]+[.045*(2*i-1)]*4)
        ax.plot(x,t[key],color=col,lw=2.1,ls="-" if not i else "--")
        if points is not None:
            for j,seed in enumerate([17,29,43]):
                values=points[points.seed==seed].set_index("group").loc[order,key]
                ax.scatter(x[1:]+(j-1)*.05,values.iloc[1:],s=18,color=col,alpha=.45)
        k=slice(1,None)
        ax.errorbar(x[k],t[key].values[k],yerr=t[key+"_sd"].values[k],color=col,fmt=m,ms=6,capsize=3,elinewidth=1.3)
    ax.errorbar(0,t[key].iloc[0],yerr=t[key+"_sd"].iloc[0],color=N,fmt="D",ms=6,capsize=3,elinewidth=1.4)
    ax.set_xticks(range(5),ticks)
    ax.set_xlim(-.27,4.27);ax.margins(y=.15)
def finish(fig,name,n=1,subtitle="PDE 가중치 λ     ·     시드 17, 29, 43의 평균 ± 표본 표준편차"):
    handles=[Line2D([],[],color=N,marker="D",ls="none",label="공통  λ = 0  (Data + IC + BC)")]
    for kind,col,m,label in styles:
        handles.append(Line2D([],[],marker=m,color=col,ls="-" if kind=="strong" else "--",lw=2,label=label))
    fig.legend(handles=handles,loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(.5,1.006),fontsize=11.6)
    fig.text(.5,.018,subtitle,ha="center",color=SOFT,fontsize=10.8)
    fig.subplots_adjust(left=.073,right=.978,bottom=.16/n,top=1-.215/n,hspace=.48,wspace=.28)
    fig.savefig(D/(name+".png"),dpi=188,facecolor="white")
    plt.close(fig)
def main():
    frozen()
    s=read("summary").set_index("group")
    b=read("by_seed")
    assert len(b)==27
    components(s,b)
    fig,axes=plt.subplots(1,2,figsize=(10.8,3.47))
    for ax,(k,l) in zip(axes,[("interp_pct","보간 오차 (%)   ·   0 < t ≤ 7 s"),("future_pct","외삽 오차 (%)   ·   7 < t ≤ 10 s")]):
        line(ax,s,k,l)
    finish(fig,"sensitivity")
    shape=[("interp_wet_interior_bias_mm","내부 두께 편향 (mm)",0),("interp_wet_interior_mm","내부 RMSE (mm)"),
           ("interp_front_mm","전선 RMSE (mm)"),("width_mm","7초 전선 폭 (mm) · 점선은 FVM",s.ref_width_mm.iloc[0]),
           ("abs_x50_mm","7초 위치 오차 · 50% 높이 (mm)"),("abs_x08_mm","7초 위치 오차 · 0.08 mm (mm)"),
           ("future_dry_exterior_false_wet_pct","외부 오탐률 (%)"),("future_dry_exterior_neg_pct","외부 음수 비율 (%)"),
           ("future_dry_exterior_mm","외부 RMSE (mm)")]
    fig,axes=plt.subplots(3,3,figsize=(14.5,10.1))
    for ax,fields in zip(axes.flat,shape):line(ax,s,*fields,points=b)
    finish(fig,"structure",3,"가로축은 λ, 작은 점은 각 시드   ·   첫 줄은 보간, 마지막 줄은 외삽   ·   FVM 3×3 전선 띠를 내부와 외부에서 제외")
    fig,axes=plt.subplots(2,3,figsize=(14.5,6.9))
    for ax,fields in zip(axes.flat,[("at7_pct","7초 오차 (%)"),("change_error_pct","7초 이후 변화량 오차 (%)"),
          ("freeze_pct","자기 7초 고정 오차 (%)"),("volume_max_pct","최대 총량 오차 (%)"),
          ("negative_mass_pct","평균 음수 부피 (%)"),("pos_volume_max_pct","음수 제외 시 최대 총량 오차 (%)")]):
        line(ax,s,*fields,points=b)
    finish(fig,"dynamics",2,"PDE 가중치 λ    ·    작은 점은 각 시드   ·    변화량 오차의 분모는 미래 FVM 두께의 L2 노름, 부피 기준은 FVM 초기값")
    fig,axes=plt.subplots(1,2,figsize=(11.3,3.9))
    p=read("profiles_summary").query("time_s==7")
    for (kind,col,_,label),ax in zip(styles,axes):
        decor(ax,label+"   ·   7초 중앙 단면 (mm)",0)
        a=p.query("group=='conditions'")
        ax.plot(a.x_mm,a.ref_mm,color=INK,lw=2.7,label="FVM")
        for j,(w,g) in enumerate(zip(ticks,options(kind))):
            a=p[p.group==g]
            ax.plot(a.x_mm,a.pred_mm,color=N if not j else col,lw=1.9,ls="--" if not j else "-",
                    alpha=1 if not j else .2*j+.18,label=w)
        ax.set(xlim=(101,151),ylim=(-.13,1.83))
        ax.set_xticks([105,115,125,135,145])
        ax.legend(ncol=3,loc="upper right",fontsize=9,frameon=False)
    fig.subplots_adjust(left=.059,right=.985,bottom=.16,top=.84,wspace=.18)
    fig.text(.5,.02,"하류 방향 x (mm)    ·    범례는 λ, 곡선은 시드별 단면의 평균",ha="center",color=SOFT)
    fig.savefig(D/"profiles.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14.5,6.9))
    for ax,(k,l) in zip(axes.flat,[("interp_pct","보간 오차 (%p)"),("future_pct","외삽 오차 (%p)"),
          ("interp_wet_interior_bias_mm","내부 두께 편향 (mm)"),("width_mm","7초 폭 (mm)"),
          ("future_dry_exterior_mm","외부 RMSE (mm)"),("volume_max_pct","최대 총량 오차 (%p)")]):
        decor(ax,l,0)
        tab=b.pivot(index="group",columns="seed",values=k)
        delta=tab.loc[options("box")[1:]].values-tab.loc[options("strong")[1:]].values
        for j,m in enumerate("os^"):
            ax.plot(range(4),delta[:,j],marker=m,lw=1.2,alpha=.65,color=[A,B,"#8870a3"][j],label=str([17,29,43][j]))
        ax.plot(range(4),delta.mean(axis=1),lw=2.4,color=INK,label="평균")
        ax.set_xticks(range(4),ticks[1:]);ax.margins(.11,.17)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",ncol=4,frameon=False)
    fig.text(.5,.02,"같은 가중치 λ에서 적분형 − 강형    ·    0보다 크면 적분형의 수치가 더 큼",ha="center",color=SOFT)
    fig.subplots_adjust(left=.07,right=.98,bottom=.118,top=.853,hspace=.53,wspace=.25)
    fig.savefig(D/"paired.png",dpi=180);plt.close(fig)
def components(s,b):
    fig,axes=plt.subplots(1,2,figsize=(12.6,4.82))
    xs=np.arange(9)
    groups=options("strong")+options("box")[1:]
    for i,(ax,period,title) in enumerate(zip(axes,("interp","future"),("보간","외삽"))):
        tab=s.loc[groups]
        base=np.zeros(9)
        decor(ax,title+"   ·   상대 오차 제곱 (%²)")
        for name,c,lab in [("wet_interior",A,"액막 내부"),("front","#e18844","전선"),("dry_exterior","#8eb4b8","마른 외부")]:
            v=tab[period+"_"+name+"_contribution_sq"].values
            ax.bar(xs,v,bottom=base,width=.7,color=c,label=lab)
            base+=v
        full=b.pivot(index="group",columns="seed",values=period+"_pct").loc[groups].values**2
        np.testing.assert_allclose(full.mean(axis=1),base,rtol=1e-7)
        for j in range(3):
            ax.scatter(xs+.135*(j-1),full[:,j],color=INK,marker="o",s=14,lw=.55,edgecolor="white",zorder=5)
        ax.set_xticks(xs,["0"]+ticks[1:]*2)
        ax.axvline(.5,color="#c9d5db",lw=.9)
        ax.axvline(4.5,color="#c9d5db",lw=.9)
        for x,method in [(0,"공통"),(2.5,"강형"),(6.5,"적분형")]:
            ax.text(x,-.16,method,transform=ax.get_xaxis_transform(),ha="center",color=SOFT)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False)
    fig.text(.5,.02,"시드마다 같은 FVM 분모로 영역별 오차 제곱을 구해 평균했다. 검은 점은 각 시드의 전체 오차 제곱이다.",ha="center",color=SOFT)
    fig.subplots_adjust(left=.06,right=.992,bottom=.212,top=.808,wspace=.19)
    fig.savefig(D/"components.png",dpi=165);plt.close(fig)
def frozen():
    data=read("direction_probes")
    fig,axes=plt.subplots(1,3,figsize=(13.6,3.78),sharey=True)
    for ax,(seed,df) in zip(axes,data.groupby("seed")):
        decor(ax,"시드 "+str(seed),0)
        for k,col,name in [("data",N,"관측"),("strong",A,"강형"),("box",B,"적분형")]:
            ax.plot(df.step/1000,df["cos_"+k],color=col,lw=1.9 if k!="data" else 1.05,
                    label=name,ls="--" if k=="box" else "-")
        ax.set(ylim=(-1.07,1.07),xlim=(15,30),xticks=[16,20,25,30])
    axes[0].set_ylabel("평균 두께를 높이는 방향과의 코사인")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False)
    fig.text(.5,.02,"학습 횟수 (천 회)    ·    λ = 0 에서 각 손실의 하강 방향을 따로 계산했다. 음수이면 액막 내부의 평균 두께가 감소한다.",ha="center",color=SOFT)
    fig.subplots_adjust(left=.066,right=.98,bottom=.185,top=.774,wspace=.148)
    fig.savefig(D/"direction.png",dpi=160);plt.close(fig)
if __name__=="__main__":main()
