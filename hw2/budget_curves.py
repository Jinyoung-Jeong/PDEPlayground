"""Aggregate the fixed post-update probes and plot budget comparisons.
OpenAI Codex assisted with these analyses and plots. No fitting or model selection.
"""
import numpy as np
import pandas as pd
from figures import plt,INK,SOFT
from design import OUT,FRACTIONS
from matplotlib.ticker import FixedLocator, FuncFormatter

B=OUT/"study30"
D=B/"budget_diagnostics"
PALETTE=["#b34521","#be8127","#008676","#3668a2","#2f3757"]
FIELDS=["data","pde","ic","bc"]
LABELS=["Data","PDE","IC","BC"]
PAIRS=["cos_data_pde","cos_data_ic","cos_data_bc","cos_ic_pde","cos_bc_pde","cos_ic_bc"]
PAIR_LABELS=["Data · PDE","Data · IC","Data · BC","PDE · IC","PDE · BC","IC · BC"]
PERIODS={"all":(0,30000),"first5k":(0,5000),"early":(0,15000),"late":(15000,30000),"last5k":(25000,30000)}
def save(x,name):
    x.to_csv(D/(name+".csv"),index=False,encoding="utf-8-sig",float_format="%.11g")


def aggregate(r,keys):
    gr=r.drop(columns=["seed"]).groupby(keys,sort=False)
    assert gr.size().eq(3).all()
    return gr.mean().join(gr.std(ddof=1).add_suffix("_sd")).reset_index()


def collect():
    z=pd.concat([pd.read_csv(D/f"probe_p{p}.csv") for p in FRACTIONS],ignore_index=True)
    assert len(z)==900 and not z.duplicated(["percent","seed","step"]).any()
    for _,a in z.groupby(["percent","seed"]):
        np.testing.assert_array_equal(a.step,np.arange(500,30001,500))
    assert z[z.step!=30000].notna().all().all()
    assert (z[[*PAIRS,"cos_data_phys","cos_data_total","cos_val_total"]].abs()<=1).all().all()
    h=pd.read_csv(B/"results"/"by_seed.csv").query("group=='hybrid'")
    chk=z[z.step==30000].merge(h,on=["percent","seed"],validate="one_to_one")
    for t in ("train","val"):
        np.testing.assert_allclose(chk[t+"_pct"],chk[t+"_rel"],rtol=2.e-5)
    save(z,"fixed")
    save(aggregate(z,["percent","step"]),"fixed_summary")
    rows=[]
    for (p,s),run in z.groupby(["percent","seed"]):
        for phase,(lo,hi) in PERIODS.items():
            f=run[(run.step>lo)&(run.step<=hi)]
            row=dict(percent=p,seed=s,phase=phase,n_probes=len(f))
            for key in ["data","pde","ic","bc","physics","val","mlp_data","mlp_val","train_rel","mlp_train_rel","val_rel","mlp_val_rel"]:
                row[key+"_first"]=f[key].iloc[0]
                row[key+"_last"]=f[key].iloc[-1]
                row[key+"_mean"]=f[key].mean()
            for key in [*PAIRS,"cos_data_phys","cos_data_total","cos_val_total","cos_val_phys","cos_val_data","cos_val_pde"]:
                row[key+"_med"]=f[key].median()
                row[key+"_mean"]=f[key].mean()
                row[key+"_neg"]=int((f[key]<0).sum())
            for key in ["g_data","g_pde","g_ic","g_bc","g_phys","g_total","pde_to_data","phys_to_data","data_slope","data_proj_pde","data_proj_ic","data_proj_bc","cancellation_ratio"]:
                row[key+"_med"]=f[key].median()
            row["phys_larger_n"]=int(f.phys_larger.sum())
            for label in ("data","val"):
                for weight in (10,25,50,100):
                    n=f"against_{label}_x{weight}"
                    row[n]=int(f[n].sum())
                row["intervals"]=int(len(f)-1)
                row[label+"_down"]=int((f[label].diff()<0).sum())
                row[label+"_start_end_pct"]=100*(f[label].iloc[-1]/f[label].iloc[0]-1)
            row["data_penalized_n"]=int((f.data_slope<1).sum())
            rows.append(row)
    a=pd.DataFrame(rows)
    save(a,"fixed_phases")
    save(aggregate(a,["percent","phase"]),"fixed_phase_summary")
    return z,a


def base(title,sub,m=2,n=2,w=13,h=7):
    fig,axs=plt.subplots(m,n,figsize=(w,h),squeeze=False)
    fig.subplots_adjust(left=.08,right=.977,bottom=.14,top=.765,hspace=.5,wspace=.21)
    fig.text(.045,.921,title,size=18,color=INK,weight="bold")
    fig.text(.045,.86,sub,size=10.6,color=SOFT)
    return fig,axs


def finish(fig,stem,caption,legend=None):
    if legend is not None:
        fig.legend(*legend,ncol=5,loc="upper right",bbox_to_anchor=(.978,.987),frameon=False,
                   handlelength=1.7,columnspacing=1.2,fontsize=10)
    fig.text(.045,.026,caption,size=9.5,color=SOFT)
    fig.text(.973,.026,"AI 활용  ·  OpenAI Codex",ha="right",size=8.8,color=SOFT)
    fig.savefig(D/(stem+".png"),facecolor="white",dpi=125)
    plt.close(fig)


def style(ax):
    ax.spines[["right","top","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cfd8e3")
    ax.tick_params(length=0,pad=6,labelsize=9.5,colors=SOFT)
    ax.grid(axis="y",color="#dae3e9",lw=.7)
    ax.set_axisbelow(True)


def curves(df,cols,titles,title,sub,stem,kind="loss"):
    nc=3 if len(cols)==6 else 2
    fig,axs=base(title,sub,2,nc,14 if nc==3 else 13.5,7.25)
    for j,(ax,k,t) in enumerate(zip(axs.flat,cols,titles)):
        style(ax)
        for p,c in zip(FRACTIONS,PALETTE):
            f=df[df.percent==p].groupby("step")[k].mean()
            if kind=="loss":
                line=f
            else:
                line=f.rolling(5,min_periods=1).mean()
            ax.plot(f.index/1000,line,lw=1.9,color=c,label=f"{p}%",alpha=.96)
        ax.set(xlim=(0,30),xticks=range(0,31,5))
        ax.axvline(15,ls=":",color="#91a3b1",lw=1.1)
        ax.set_title(t,loc="left",fontsize=12,weight="bold",pad=7)
        if kind=="cos":
            ax.set(ylim=(-1.03,1.03),yticks=[-1,-.5,0,.5,1])
            ax.axhline(0,color="#78899a",lw=1)
        else:
            ax.set_yscale("log")
            ax.minorticks_off()
            lo,hi=ax.get_ylim()
            grid=[d*10.**e for e in range(-7,1) for d in (1,2,3,5,7)]
            grid=[v for v in grid if lo<=v<=hi]
            ax.yaxis.set_major_locator(FixedLocator(grid[::max(1,int(np.ceil(len(grid)/6)))]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:.6f}".rstrip("0").rstrip(".")))
        if j>=nc: ax.set_xlabel("학습 갱신 (천 회)",size=10)
    view="세 시드 평균" if kind=="loss" else "세 시드 평균의 직전 5개 기록 이동평균"
    finish(fig,stem,view+"   ·   500회 간격 측정   ·   세로 점선은 15,000회   ·   "+("음수는 두 항의 기울기 방향이 서로 충돌함을 뜻합니다." if kind=="cos" else "세로축은 로그 눈금이며 패널별 범위가 다릅니다."),axs.flat[0].get_legend_handles_labels())


def summary_grid(f):
    keys=[*PAIRS,"cos_data_phys","cos_data_total"]
    labels=[*PAIR_LABELS,"Data · 물리 합","Data · 전체"]
    fig,axes=plt.subplots(1,2,figsize=(13.2,6.4),sharey=True)
    fig.subplots_adjust(left=.136,right=.947,top=.747,bottom=.176,wspace=.10)
    fig.text(.048,.91,"기울기가 충돌하는 손실 조합",fontsize=19,color=INK,weight="bold")
    fig.text(.048,.842,"각 시드의 구간별 코사인 중앙값을 구한 뒤 세 시드를 평균했습니다.  −1은 정반대, 0은 직교, +1은 같은 방향입니다.".replace("−","-"),fontsize=11,color=SOFT)
    for ax,(phase,subtitle) in zip(axes,[("early","전반   /   500–15,000회"),("late","후반   /   15,500–30,000회")]):
        part=f[f.phase==phase].groupby("percent")[[k+"_med" for k in keys]].mean()
        vals=part.T.values
        im=ax.imshow(vals,cmap="RdBu",vmin=-1,vmax=1,aspect="auto")
        ax.set(xticks=range(5),xticklabels=[str(p)+"%" for p in FRACTIONS],yticks=range(len(labels)),yticklabels=labels)
        ax.tick_params(length=0,pad=8)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.set_title(subtitle,loc="left",weight="bold",pad=9,size=12)
        for (j,i),v in np.ndenumerate(vals):
            ax.text(i,j,f"{v:+.2f}",color="white" if abs(v)>.54 else INK,ha="center",va="center",fontsize=11,weight="bold" if j in (0,6,7) else "normal")
        ax.axhline(5.5,color="white",lw=3)
    fig.colorbar(im,cax=fig.add_axes([.957,.176,.009,.571]),ticks=[-1,-.5,0,.5,1])
    finish(fig,"cosine_matrix","붉은색은 음수, 푸른색은 양수입니다.  물리 합 = PDE + IC + BC의 기울기 합, 전체 = Data + 물리 합입니다.")

def main():
    z,phases=collect()
    # At unchanged weights vary only the PDE coefficient. No optimizer replay.
    rows=[]
    for (pct,seed),r in z[z.step>15000].groupby(["percent","seed"]):
        for w in (0.,.25,.5,1.,2.):
            # g_D dot (g_D + w g_PDE + g_IC + g_BC) / ||g_D||²
            proj=r.data_slope+(w-1.)*r.data_proj_pde
            if w==1.: assert (proj.lt(0)==r.cos_data_total.lt(0)).all()
            rows.append(dict(percent=pct,seed=seed,pde_weight=w,n=len(r),
                             data_opposed=int(proj.lt(0).sum()),projection_median=proj.median(),
                             data_plus_pde_opposed=int((1+w*r.data_proj_pde).lt(0).sum())))
    local=pd.DataFrame(rows)
    save(local,"local_weight_check")
    save(aggregate(local,["percent","pde_weight"]),"local_weight_check_summary")
    curves(z,FIELDS,LABELS,"고정 평가점의 항별 손실","Hybrid   /   각 예산의 전체 학습점과 공통 물리 평가점에서 계산한 스케일 적용 후의 평균제곱 손실","fixed_losses","loss")
    curves(z,["g_"+x for x in FIELDS],LABELS,"손실별 파라미터 기울기 크기","Hybrid   /   고정 평가점에서 모든 파라미터에 대해 계산한 각 손실의 기울기 L₂ 노름","fixed_norms","norm")
    curves(z,PAIRS,PAIR_LABELS,"여섯 쌍의 기울기 코사인 유사도","Hybrid   /   동일한 체크포인트에서 평가한 네 가지 손실의 모든 쌍","cosine_curves","cos")
    curves(z,["cos_data_phys","cos_data_total","cos_val_data","cos_val_phys"],["Data · 물리 합","Data · 전체","검증 · Data","검증 · 물리 합"],"물리 항을 더하면 방향이 어떻게 달라질까?","검증 기울기는 공통 검증점 14만 개에서 사후 측정했으며 학습에는 사용하지 않았습니다.","cosine_sums","cos")
    summary_grid(phases)

if __name__=="__main__":
    main()
