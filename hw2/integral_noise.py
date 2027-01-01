"""PDE-only batch noise at six frozen final fields. No parameter updates.
Run python -B hw2/integral_noise.py. OpenAI Codex assisted with analysis and code.
"""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
import csv
import json
from pathlib import Path

import sys
if "--plot" not in sys.argv:
    import torch
    from train import Field
    from physics_loss import T_SCALE,T_END,BOX,strong,box_residual
import numpy as np
import design as d

D=d.OUT/"study30"/"integral"
N=64
MODES=("strong504","inner504","inner21","box21")


def write(stem, rows):
    with (D/f"noise_{stem}.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def diagnostic(net, seed):
    # The same common random numbers are used at both frozen fields for each seed.
    rng=torch.Generator().manual_seed(719324+seed)
    extent=torch.tensor([1.,1.,T_END])
    width=torch.tensor(BOX)
    batches={mode:[] for mode in MODES}
    for trial in range(N):
        u=torch.rand((504,3),generator=rng)
        centers=width/2+u*(extent-width)
        for mode,xyz in zip(MODES,(u*extent,centers,centers[:21],u[:21])):
            net.zero_grad(set_to_none=True)
            r=box_residual(net,xyz) if mode=="box21" else strong(net,xyz)
            loss=(T_SCALE*r).square().mean()
            loss.backward()
            g=torch.cat([a.grad.flatten() for a in net.parameters()]).double()
            assert g.numel()==17153 and torch.isfinite(g).all()
            batches[mode].append(g)
    for mode,values in batches.items():
        v=torch.stack(values)
        mean=v.mean(dim=0)
        sigma=((v-mean).square().sum()/(N-1)).sqrt()
        batch_norm=v.norm(dim=1)
        leave=(N*mean-v)/(N-1)
        cos=torch.nn.functional.cosine_similarity(v,leave,dim=1)
        assert torch.allclose(sigma.square(),v.var(dim=0,correction=1).sum())
        yield mode, dict(mean_grad_norm=float(mean.norm()),mean_batch_norm=float(batch_norm.mean()),
                         noise_rms=float(sigma),relative_noise=float(sigma/mean.norm()),
                         loo_cos_mean=float(cos.mean()),loo_cos_median=float(cos.median()),
                         loo_negative_pct=float((cos<0).double().mean()*100),
                         relative_mean_se=float(sigma/mean.norm()/(N**.5))),batch_norm,cos


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    items=sum([json.loads((p/"manifest.json").read_text(encoding="utf-8")) for p in (D.parent,D)],[])
    paths={(r["group"],r["seed"]):Path(r["path"]) for r in items if r["percent"]==10}
    rows, detail, summary=[],[],[]
    for field in ("hybrid","box"):
        for seed in d.SEEDS:
            net=Field("tanh").eval()
            frozen=torch.load(paths[field,seed]/"model_30000.pt",map_location="cpu",weights_only=True)
            net.load_state_dict(frozen)
            for mode,stats,norms,cos in diagnostic(net,seed):
                key=dict(field=field,seed=seed,mode=mode)
                rows.append(dict(**key,batches=N,**stats))
                detail.extend(dict(**key,batch=i+1,gradient_norm=float(n),loo_cos=float(c))
                              for i,(n,c) in enumerate(zip(norms,cos)))
            assert all(torch.equal(v,frozen[k]) for k,v in net.state_dict().items())
        for mode in MODES:
            group=[r for r in rows if r["field"]==field and r["mode"]==mode]
            assert len(group)==3
            record=dict(field=field,mode=mode)
            for k in stats:
                x=[r[k] for r in group]
                record[k]=float(np.mean(x))
                record[k+"_sd"]=float(np.std(x,ddof=1))
            summary.append(record)
            print(field,mode,*(f"{record[k]:.5g}" for k in ("mean_grad_norm","noise_rms","relative_noise","loo_cos_mean","relative_mean_se")),flush=True)
    write("by_seed",rows)
    write("batches",detail)
    write("summary",summary)


def plot():
    # Run with --plot. Re-open in a separate interpreter to isolate OpenMP runtimes.
    from figures import plt,INK,SOFT
    with (D/"noise_summary.csv").open(encoding="utf-8-sig") as f:
        t={(r["field"],r["mode"]):r for r in csv.DictReader(f)}
    fig,axs=plt.subplots(1,2,figsize=(12.8,4.6))
    fig.subplots_adjust(left=.145,right=.966,top=.713,bottom=.22,wspace=.17)
    fig.text(.035,.879,"독립된 위치 수와 PDE 기울기의 변동",weight="bold",size=17)
    fig.text(.035,.802,"각 30,000회 체크포인트에서 64개 배치를 다시 뽑았다. 오차 막대는 시드 3개의 표본 표준편차다.",color=SOFT,size=10.5)
    for j,(ax,key,title) in enumerate(zip(axs,["relative_noise","loo_cos_mean"],["상대 잡음  ·  작을수록 일관됨","나머지 63개 배치의 평균과 코사인  ·  클수록 일관됨"])):
        y=np.arange(len(MODES))
        for fld,c,dy in (("hybrid","#176c9c",-.13),("box","#087d71",.13)):
            r=[t[fld,k] for k in MODES]
            ax.errorbar([float(w[key]) for w in r],y+dy,
                        xerr=[float(w[key+"_sd"]) for w in r],marker="o" if fld=="hybrid" else "D",
                        ms=5.5,lw=1.4,color=c,capsize=3,linestyle="none",
                        label=("Hybrid" if fld=="hybrid" else "Integral")+" 가중치")
        ax.set_yticks(y,["강형 504점","강형 504중심","강형 21중심","적분 21상자"] if not j else [""]*4)
        ax.set_title(title,loc="left",pad=9,weight="bold",size=11)
        ax.set(xlim=(0,6 if not j else 1),ylim=(3.54,-.54))
        ax.tick_params(length=0,pad=5)
        ax.grid(axis="x",color="#dae5ec",lw=.8)
        ax.axhline(1.5,color="#cfdce5",lw=1,ls="--")
        ax.spines[["top","right","left"]].set_visible(False)
    fig.legend(*axs[0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.974,.98),ncol=2,frameon=False,fontsize=10)
    fig.text(.035,.043,"강형 504점은 전체 훈련 영역에서, 나머지는 상자 중심 범위에서 추출했다. 상대 잡음은 기울기 산포를 평균 벡터의 크기로 나눈 값이다.",size=9.2,color=SOFT)
    fig.text(.977,.043,"지원  ·  OpenAI Codex",size=8.2,color=SOFT,ha="right")
    fig.savefig(D/"noise_comparison.png",dpi=125)
    plt.close(fig)


if __name__=="__main__":
    import subprocess
    if "--plot" in sys.argv:
        plot()
    else:
        main()
        subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--plot"],check=True)
