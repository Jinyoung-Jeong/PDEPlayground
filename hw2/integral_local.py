"""Check local mass balance of all three 10% hybrids, independently of their losses.

Run python -B hw2/integral_local.py, or --groups hybrid improved to populate
partial measurements before the box training is complete. No training here.
OpenAI Codex helped with the checks, analysis, and graphic.
"""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
from pathlib import Path
import json
import subprocess
import sys
import time
if "--plot" not in sys.argv and __name__=="__main__":
    import torch
import numpy as np
import pandas as pd
import design as d

ROOT = d.OUT/"study30"
DEST = ROOT/"integral"
GROUPS = ("hybrid","improved","box")
ZONES = ("front","wet_interior","dry_exterior")
WIDTHS = (2,4,8)
Q = (2,4,8,12)
N = 96
A,B = d.gc.coefficients(d.CFG["angle"],d.CFG["nu"])
TAU = d.CFG["radius"]/(A+B/d.CFG["radius"])
COUNT = 32

def centers():
    """Shared independent stratified sample. The largest box fits every center."""
    rng = np.random.default_rng(81304)
    blocks = []
    with np.load(d.OUT/"reference.npz") as f:
        h = f["frames"]
    margin = WIDTHS[-1]//2
    domain = np.zeros((N,N),bool)
    domain[margin:-margin,margin:-margin] = True
    for k in range(10,201,20):
        wet = h[k]>=d.WET
        neighbors = [np.roll(wet,(i,j),axis=(0,1)) for i in (-1,0,1) for j in (-1,0,1)]
        front = np.logical_or.reduce(neighbors)&~np.logical_and.reduce(neighbors)
        masks = [front,wet&~front,~wet&~front]
        assert np.all(sum(masks)==1)
        for zone,mask in zip(ZONES,masks):
            ids = np.flatnonzero(mask&domain)
            row,col = np.divmod(rng.choice(ids,size=COUNT,replace=False),N)
            blocks.append(pd.DataFrame(dict(
                period="train" if k<140 else "future",time_s=k/20,zone=zone,
                weight=len(ids)/domain.sum()/COUNT,x=(col+.5)/N,y=(row+.5)/N,
                t=k/200,cell_h_mm=h[k,row,col]*4)))
    df = pd.concat(blocks,ignore_index=True)
    np.testing.assert_allclose(df.groupby("time_s").weight.sum(),1)
    return df


def gauss(order,n):
    # Root iteration avoids loading a second, LAPACK-linked OpenMP runtime.
    p=np.cos(np.pi*(np.arange(order)+.75)/(order+.5))
    for _ in range(12):
        prev,pol=np.ones_like(p),p
        for k in range(2,order+1):
            prev,pol=pol,((2*k-1)*p*pol-(k-1)*prev)/k
        dp=order*(prev-p*pol)/(1-p*p)
        p=p-pol/dp
    w=2/((1-p*p)*dp**2)
    for k in range(2*order):
        assert abs((w*p**k).sum()-(0 if k%2 else 2/(k+1)))<1e-13
    mesh=lambda x: np.stack(np.meshgrid(*([x]*n),indexing="ij"),axis=-1).reshape(-1,n)
    return mesh(p/2), mesh(w/2).prod(axis=1)


def functions(net):
    """Compute q and r from explicit derivatives of a two-hidden-layer Tanh MLP.
    The trained normalization buffer is used verbatim. Compute in float64.
    """
    import torch
    w,b = net.net[0].weight.T,net.net[0].bias
    v,c = net.net[2].weight.T,net.net[2].bias
    u,e = net.net[4].weight.T,net.net[4].bias
    d0 = net.scale[:,None]*w
    def compute(coords,axis):
        results=[]
        with torch.no_grad():
            for z in torch.from_numpy(coords.reshape(-1,3)).split(4096):
                f = torch.tanh((z*net.scale-1)@w+b)
                g = torch.tanh(f@v+c)
                h = g@u+e
                if axis==2:
                    results.append(h)
                    continue
                a1 = 1-f*f
                a2 = 1-g*g
                def d1(i):
                    return (a1*d0[i])@v
                def derivative(dg):
                    return (a2*dg)@u
                if axis is None:
                    dx,dy,dt = d1(0),d1(1),d1(2)
                    hx,hy,ht = derivative(dx),derivative(dy),derivative(dt)
                    lap1 = (-2*f*a1*(d0[0]**2+d0[1]**2))@v
                    lap = derivative(lap1 - 2*g*(dx*dx+dy*dy))
                    ans = ht + 3*A*h*h*hx-B*(3*h*h*(hx*hx+hy*hy)+h**3*lap)
                else:
                    ans = h**3*((A if axis==0 else 0)-B*derivative(d1(axis)))
                results.append(ans)
        return torch.cat(results).numpy().reshape(coords.shape[:-1])
    return compute


def faces(f,c,w,order):
    """Volume-normalized net face balance multiplied by TAU."""
    unit,weights = gauss(order,2)
    result = np.zeros(len(c))
    for axis in range(3):
        pos = np.empty((len(unit),3))
        pos[:,axis] = .5
        pos[:,[k for k in range(3) if k!=axis]] = unit
        plus=f(c[:,None,:]+pos*w,axis)
        pos[:,axis] = -.5
        minus=f(c[:,None,:]+pos*w,axis)
        result+=((plus-minus)*weights).sum(axis=1)/w[axis]
    return TAU*result


def evaluate(run,center):
    import torch
    import physics_loss as pl
    from train import Field
    net=Field("tanh").eval()
    path=Path(run["path"])
    cfg=json.loads((path/"config.json").read_text(encoding="utf-8"))
    assert all(cfg[k]==v for k,v in dict(seed=run["seed"],group=run["group"],percent=10,
                     updates=30000,activation="tanh",hidden=[128,128]).items())
    net.load_state_dict(torch.load(path/"model_30000.pt",map_location="cpu",weights_only=True))
    net=net.double().requires_grad_(False)
    cn=center[["x","y","t"]].values
    field=functions(net)
    r=TAU*field(cn,None)
    ref=TAU*pl.strong(net,torch.from_numpy(cn)).detach().numpy().ravel()
    np.testing.assert_allclose(r,ref,rtol=2e-10,atol=1e-11)
    checked=[]
    for cells in WIDTHS:
        width=np.array([cells/N,cells/N,.025])
        assert np.all(cn-width/2>0) and np.all(cn+width/2<1)
        vals={f"balance_q{q}":faces(field,cn,width,q) for q in Q}
        train=center.period.to_numpy()=="train"
        unit=(cn[train]-width/2)/(np.array([1.,1.,.7])-width)
        chk=TAU*pl.box_residual(net,torch.from_numpy(unit),widths=tuple(width))
        np.testing.assert_allclose(vals["balance_q2"][train],chk.detach().numpy().ravel(),
                                   rtol=2e-10,atol=1e-11)
        # Strong residual inside the box. Jensen gap is cancellation in a
        # signed average before squaring. No comparison of raw training losses.
        unit,wt=gauss(5,3)
        rv=TAU*field(cn[:,None,:]+unit*width,None)
        vals["strong_vol_mean"]=(rv*wt).sum(1)
        vals["strong_vol_sq"]=(rv**2*wt).sum(1)
        vals["strong_vol_abs"]=(np.abs(rv)*wt).sum(1)
        assert np.all(vals["strong_vol_mean"]**2<=vals["strong_vol_sq"]+1e-10)
        checked.append(center.assign(group=run["group"],seed=run["seed"],cells=cells,
                                     r_center=r,**vals))
    return pd.concat(checked,ignore_index=True)


def run(groups,seeds):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source=json.loads((ROOT/"manifest.json").read_text(encoding="utf-8"))
    if "box" in groups:
        source.extend(json.loads((DEST/"manifest.json").read_text(encoding="utf-8")))
    runs={(r["group"],r["seed"]):r for r in source if r["percent"]==10}
    c=centers()
    for group in groups:
        for seed in seeds:
            t=time.perf_counter()
            raw=evaluate(runs[group,seed],c)
            raw.to_csv(DEST/f"local_{group}_{seed}.csv",index=False,float_format="%.14g")
            print(group,seed,len(raw),f"{time.perf_counter()-t:.1f} s",flush=True)



def aggregate(data,per_time=False):
    rows=[]
    keys=["group","seed","period","cells"]+(["time_s"] if per_time else [])
    for values,block in data.groupby(keys,sort=False):
        for zone in ("all",)+ZONES:
            df=block if zone=="all" else block[block.zone==zone]
            wt=df.weight/df.weight.sum()
            avg=lambda r: float((wt*r).sum())
            rms=lambda r: avg(r**2)**0.5
            div=df.balance_q12
            rows.append(dict(**dict(zip(keys,values)),zone=zone,n_centers=len(df),
                        area_fraction=df.weight.sum()/block.weight.sum(),
                        flux_rms=rms(div),flux_mae=avg(abs(div)),flux_mean=avg(div),
                        thickness_defect_rms_mm=rms(div)*d.gc.H*1000*.025/TAU,
                        strong_rms=rms(df.r_center),strong_vol_rms=avg(df.strong_vol_sq)**.5,
                        cancel_pct=100*(1-avg(abs(df.strong_vol_mean))/avg(df.strong_vol_abs)),
                        within_box_var_pct=100*(1-avg(df.strong_vol_mean**2)/avg(df.strong_vol_sq)),
                        **{f"q{q}_diff_rms":rms(df[f"balance_q{q}"]-div) for q in Q[:-1]},
                        vol_face_diff_rms=rms(df.strong_vol_mean-div)))
    return pd.DataFrame(rows)


def summarize(df,cols):
    keys=[c for c in df.columns if c not in cols+["seed"]]
    by=df.groupby(cols,sort=False)[keys]
    assert by.size().eq(3).all()
    return by.mean().join(by.std(ddof=1).add_suffix("_sd")).reset_index()


def write_tables(groups):
    chunks=[]
    for group in groups:
        for seed in d.SEEDS:
            part=pd.read_csv(DEST/f"local_{group}_{seed}.csv")
            assert part.group.eq(group).all() and part.seed.eq(seed).all() and len(part)==3*COUNT*10*3
            assert np.isfinite(part.select_dtypes(include=np.number).values).all()
            if chunks:
                pd.testing.assert_frame_equal(chunks[0][["x","y","t","zone","weight","cells"]],
                                              part[["x","y","t","zone","weight","cells"]])
            chunks.append(part)
    raw=pd.concat(chunks,ignore_index=True)
    rows=aggregate(raw)
    s=summarize(rows,["group","period","cells","zone"])
    per_time=aggregate(raw,per_time=True)
    per_time_agg=summarize(per_time,["group","period","time_s","cells","zone"])
    assert len(per_time)==len(groups)*3*10*3*4
    test=per_time[per_time.zone=="all"].copy()
    test["r2"]=test.flux_rms**2
    field=["group","seed","period","cells"]
    derived=test.groupby(field).r2.mean().sort_index()
    ref=rows[rows.zone=="all"].set_index(field).flux_rms.sort_index()**2
    np.testing.assert_allclose(derived.values,ref.values,rtol=1e-11)
    assert len(rows)==len(groups)*3*2*3*4
    for name,u in [("by_seed",rows),("summary",s),("time",per_time),("time_summary",per_time_agg)]:
        u.to_csv(DEST/f"local_{name}.csv",index=False,float_format="%.11g")
    diff=[]
    for baseline in ("hybrid","improved"):
        idx=["seed","period","cells","zone"]
        dcols=["flux_rms","strong_rms","strong_vol_rms","cancel_pct","within_box_var_pct"]
        x=rows[rows.group=="box"].set_index(idx)[dcols]
        y=rows[rows.group==baseline].set_index(idx)[dcols]
        diff.append((x-y).reset_index().assign(comparison=f"box-{baseline}"))
    paired=pd.concat(diff,ignore_index=True)
    paired.to_csv(DEST/"local_paired.csv",index=False,float_format="%.11g")
    summarize(paired,["comparison","period","cells","zone"]).to_csv(
        DEST/"local_paired_summary.csv",index=False,float_format="%.11g")
    return rows,s


def plot(s):
    from figures import plt, INK, SOFT
    colors=["#1B5A99","#82529D","#BB4B1C"]
    labels=["Hybrid","Adaptive","Integral"]
    fig,axes=plt.subplots(2,3,figsize=(14,7.2))
    fig.subplots_adjust(left=.08,right=.97,top=.784,bottom=.144,wspace=.31,hspace=.58)
    fig.text(.047,.919,"같은 시공간 상자에서 측정한 국소 질량 수지",size=18,weight="bold",color=INK)
    fig.text(.047,.854,"최종 30,000회  ·  10% 관측  ·  상자 시간 폭 0.25초  ·  세 시드 평균 ± 표본 표준편차",size=11,color=SOFT)
    for i,(period,span) in enumerate([("train","0–7초"),("future","7–10초")]):
        for j,(title,xlabels) in enumerate([("중심점 강형과 상자별 수지",["강형","2셀","4셀","8셀"]),
                                       ("4셀 상자 중심의 FVM 분류",["전선","젖은 내부","마른 외부"]),
                                       ("상자 내 부호 상쇄율",["2셀","4셀","8셀"])]):
            ax=axes[i,j]
            ax.set_title(f"{span}   /   {title}",loc="left",weight="bold",size=11.5,pad=10)
            ax.set_axisbelow(True)
            ax.grid(axis="y",color="#dbe3e7",lw=.7)
            ax.spines[["top","right","left"]].set_visible(False)
            ax.tick_params(length=0,pad=5,labelsize=10)
            for k,(g,label,c) in enumerate(zip(GROUPS,labels,colors)):
                q=s[(s.period==period)&(s.group==g)].set_index(["cells","zone"])
                out=[]
                if j==0:
                    out=[(4,"all","strong_rms")]+[(m,"all","flux_rms") for m in WIDTHS]
                elif j==1:
                    out=[(4,z,"flux_rms") for z in ZONES]
                else:
                    out=[(m,"all","cancel_pct") for m in WIDTHS]
                points=np.asarray([[q.loc[(m,z),v],q.loc[(m,z),v+"_sd"]] for m,z,v in out])
                scale=1 if j==2 else 1000
                ax.bar(np.arange(len(out))+(k-1)*.245,points[:,0]*scale,width=.224,
                       color=c,label=label,yerr=points[:,1]*scale,error_kw={"ecolor":INK,"lw":1.15,"capsize":2.8})
            ax.set_xticks(range(len(xlabels)),xlabels)
            ax.set_ylabel("상쇄 (%)" if j==2 else "무차원 RMS × 1,000",size=10)
            ax.set_ylim(bottom=0)
    for a,b in zip(*axes):
        ylim=max(a.get_ylim()[1],b.get_ylim()[1])*1.02
        a.set_ylim(0,ylim)
        b.set_ylim(0,ylim)
    fig.legend(*axes[0,0].get_legend_handles_labels(),frameon=False,loc="upper right",
               bbox_to_anchor=(.978,.975),ncol=3,fontsize=11)
    fig.text(.05,.065,"강형은 중심의 점별 잔차, 상자 수지는 12×12점 면 구적으로 계산한 순유출량과 질량 변화의 합을 부피로 나눈 잔차입니다. 둘 모두 같은 시간 척도를 곱했습니다.",color=SOFT,size=9.5)
    fig.text(.05,.023,"상쇄율은 상자 안의 부호 있는 평균과 절댓값 평균 간 차이를 나타냅니다. 상쇄율이 커도 FVM과의 두께 오차가 작다는 뜻은 아닙니다.",color=SOFT,size=9.5)
    fig.text(.97,.023,"AI 활용  ·  OpenAI Codex",color=SOFT,size=8.7,ha="right")
    fig.savefig(DEST/"local_balance.png",facecolor="white",dpi=150)
    plt.close(fig)



def report():
    rows,summary=write_tables(GROUPS)
    plot(summary)
    t=summary[summary.zone=="all"].set_index(["group","period","cells"])
    name=dict(hybrid="Hybrid",improved="Adaptive",box="Integral")
    times=dict(train="0–7초",future="7–10초")
    def stat(r,key):
        return f"{r[key]:.5f} ± {r[key+'_sd']:.5f}"
    def line(g,period):
        r=t.loc[(g,period,4)]
        values=" | ".join(stat(t.loc[(g,period,n)],"flux_rms") for n in WIDTHS)
        return f"| {name[g]} | {times[period]} | {stat(r,'strong_rms')} | {values} | {r.cancel_pct:.2f} ± {r.cancel_pct_sd:.2f} |"
    def paired(g,period):
        raw=rows[(rows.zone=="all")&(rows.cells==4)&(rows.period==period)].pivot(
            index="seed",columns="group",values="flux_rms")
        diff=raw["box"]-raw[g]
        x=" | ".join(f"{diff.loc[k]:+.6f}" for k in d.SEEDS)
        return f"| Integral − {name[g]} | {times[period]} | {x} | {diff.mean():+.6f} ± {diff.std(ddof=1):.6f} |"
    def convergence(n):
        b=rows[rows.cells==n]
        keys=["q2_diff_rms","q4_diff_rms","q8_diff_rms","vol_face_diff_rms"]
        vals=" | ".join(f"{(b[k]/b.flux_rms).max():.3g}" for k in keys)
        return f"| {n}셀 | {vals} |"
    main="\n".join(line(g,p) for p in times for g in GROUPS)
    diffs="\n".join(paired(g,p) for p in times for g in GROUPS[:2])
    conv="\n".join(convergence(n) for n in WIDTHS)
    assert (rows.q8_diff_rms/rows.flux_rms).max()<.001
    assert (rows[rows.cells==4].vol_face_diff_rms/rows[rows.cells==4].flux_rms).max()<.005
    chk=(rows[rows.cells==4].q2_diff_rms/rows[rows.cells==4].flux_rms).max()
    r=t.loc[("box","train",4)]
    print(main, diffs, conv, sep="\n")
    note=f"""# 10% Hybrid의 국소 질량 수지 검산

고정된 마지막 30,000회 모델들의 유량과 두께를 같은 상자에서 적분했다. 아래 잔차는 신경망 자체가 예측한 값들의 질량 수지 오차다. FVM 두께와의 일치도, 음수 예측, 전체 영역의 순질량 변화는 각각 별도의 지표로 봐야 한다. 작은 잔차만으로 올바른 전선을 얻었다고 판단할 수 없다. 어디서나 0인 두께장도 수지는 정확하다.

![공통 국소 수지와 부호 상쇄](local_balance.png)

## 측정 조건

- 총 10개 시각 중 0.5, 1.5, …, 6.5초가 학습 시간 영역이고 7.5, 8.5, 9.5초가 미래 영역이다. 학습 또는 모델 선택에 사용하지 않은 사후 진단이다.
- 각 시각의 FVM 0.08 mm 기준 3×3 전선 띠, 젖은 내부, 마른 외부에서 각각 셀 중심 32개를 비복원으로 뽑았다. 난수 시드는 81304로 모든 모델과 크기에 동일하다. 상자 중심의 분류이므로 상자 내부에 다른 영역이 포함될 수 있다.
- 시간 폭은 0.25초, 가로와 세로 폭은 각각 2·4·8셀(약 4.17·8.33·16.67 mm)이다. 8셀 상자가 영역을 넘어가지 않도록 바깥쪽 네 셀을 중심 후보에서 뺐다. 예측의 경계 조건을 구적에 별도로 강제하지 않았다. 전체 통계는 시각마다 측정 가능한 88×88셀에서 실제 면적 비중으로 가중했다. 한 모델에 960개 중심, 크기별 960상자, 총 2,880상자다.
- 물리 유량은 qₓ = Ah³ − Bh³hₓ, qᵧ = −Bh³hᵧ이다. 무차원 시공간 유량 F = (qₓ, qᵧ, h)를 썼다. 세 축별로 마주보는 면에서 해당 F 성분의 평균 차를 각 축 폭으로 나눠 합했다. 이 값에 학습과 동일한 τ = {TAU:.8f}를 곱하면 잔차 R = τ∮F·n / |상자|를 얻는다. 면 평균에는 12×12점 가우스 구적을 사용했다. 별도로 중심점의 강형 잔차 τ∇·F도 평가했다.
- 입력 변환을 포함한 Tanh 두 은닉층의 1·2차 미분을 이중정밀도로 직접 전개했다. 중심점의 강형 전 값, 학습 구간 2×2 면 구적 전 값을 각각 별도 자동미분 구현과 대조했다. 전선 분류에만 FVM을 쓰고 잔차는 부호 있는 예측 두께로 계산했다.

## 세 시드의 평균 ± 표본 표준편차

작을수록 상자 평균 질량 수지를 잘 만족한다. 강형과 상자 잔차는 동일한 무차원 척도를 썼지만 서로 다른 함수를 측정한다. 상자 크기가 달라지면 잔차의 평활화 정도가 달라진다.

| 모델 | 시간 | 점별 강형 RMS | 2셀 RMS | 4셀 RMS | 8셀 RMS | 4셀 부호 상쇄율 (%) |
|---|---|---:|---:|---:|---:|---:|
{main}

## 같은 시드의 4셀 RMS 차이

음수는 Integral의 국소 수지 RMS가 더 작다는 뜻이다. 세 시드는 서로 다른 초기조건이 아니다.

| 비교 | 시간 | 17 | 29 | 43 | 평균 ± 표본 표준편차 |
|---|---|---:|---:|---:|---:|
{diffs}

## 반증 검사

면적분 부호 오류나 큰 구적 오차로 보이는 효과인지 확인했다. 각 12×12 기준 잔차와 대조값 차이의 RMS를 기준 잔차의 RMS로 나눠 모델·시드·구간·영역별 최댓값을 표시했다. 아래 값은 백분율이 아닌 비율이다. 마지막 열은 상자 내부 강형 잔차를 5³ 가우스 점에서 직접 체적 평균한 값과의 차이다. 학습 크기인 4셀에서 2×2 구적의 최대 상대 RMS 차이는 {100*chk:.3f}%였다. 이 검사는 최종 가중치에서의 수치 수렴만 확인한다.

| 공간 폭 | 2×2 면 | 4×4 면 | 8×8 면 | 5³ 체적 |
|---|---:|---:|---:|---:|
{conv}

부호 상쇄율은 체적 구적으로 계산한 100 × (1 − E박스 |평균박스 r| / E박스 평균박스 |r|)이다. 양과 음의 국소 강형 잔차가 한 상자 안에서 상쇄되면 커진다. Integral의 학습 영역 4셀 상자에서 이 상쇄율은 {r.cancel_pct:.2f}%이며, 별도로 제곱 평균과 평균 제곱의 차이가 제곱 평균에서 차지하는 비율은 {r.within_box_var_pct:.2f}%였다. 즉 미분 차수와 함께 손실이 공간·시간에 걸쳐 잔차를 평균하는 방식도 바뀌었다. 미분 차수 감소만의 인과효과는 이 실험에서 분리되지 않는다.

표준편차는 신경망 훈련 시드 사이의 변동을 나타낸다. 평가 상자의 추출에 따른 불확실성이나 다른 초기조건에 대한 일반화까지 측정하지 않는다.

[시드별 집계](local_by_seed.csv) · [모델별 평균과 표준편차](local_summary.csv) · [시드별 차이](local_paired.csv) · [차이 집계](local_paired_summary.csv) · [시각·시드별](local_time.csv) · [시각별 집계](local_time_summary.csv)

저장소 루트에서 `python -B hw2/integral_local.py` 명령으로 재현할 수 있다. AI 활용 고지 · OpenAI Codex가 코드와 검산, 그림, 문서 작성을 도왔다.
"""
    (DEST/"local_notes.md").write_text(note,encoding="utf-8")



if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups",choices=GROUPS,nargs="+",default=GROUPS)
    parser.add_argument("--plot",action="store_true")
    parser.add_argument("--seeds",type=int,nargs="+",choices=d.SEEDS,default=d.SEEDS)
    options=parser.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    if options.plot:
        report()
    else:
        run(options.groups,options.seeds)
        if set(options.groups)==set(GROUPS) and set(options.seeds)==set(d.SEEDS):
            subprocess.run([sys.executable,"-B",__file__,"--plot"],check=True)
