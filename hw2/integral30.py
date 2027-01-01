"""Matched 30k integral extension of the original fixed 10% Hybrid (no old outputs edited).
AI use: OpenAI Codex assisted with implementation and checks.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import train
import design as d
import physics_loss as pl

B=d.OUT/"study30"
OUT=B/"integral"
def read(f):
    return json.loads(f.read_text(encoding="utf-8"))

def plan(seed):
    conditioning,=[r for r in train.plan() if r["group"]=="hybrid" and r["percent"]==10 and r["seed"]==seed]
    cfg=dict(conditioning,group="box",residual="box",updates=30000)
    old,=[r for r in read(B/"manifest.json") if r["group"]=="hybrid" and r["percent"]==10 and r["seed"]==seed]
    ref=read(Path(old["path"])/"config.json")
    assert {k for k in cfg if cfg[k]!=ref[k]}=={"group","residual"}
    path=OUT/"runs"/train.tag(cfg)
    return cfg,dict(group="box",percent=10,seed=seed,path=str(path),films=str(path),source="integral")

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    pl.check()
    assert tuple(pl.BOX)==(4/96,4/96,.025) and pl.T_END==.7
    # Independent volume integration of a smooth manufactured 3D field.
    # A quadratic in time, linear in space, and nonzero mixed derivatives.
    rng=torch.Generator().manual_seed(529)
    units=torch.rand(30,3,dtype=torch.float64,generator=rng)
    def field(z):
        x,y,t=z.split(1,dim=1)
        return .3+.06*x-.08*y+.11*t+.13*x*y+.21*t*t
    def volume(width):
        # Six-node Gauss-Legendre rule on [-1,1]. Avoid loading a second BLAS runtime.
        a=np.array([.2386191860831969,.6612093864662645,.9324695142031521])
        a=np.r_[-a[::-1],a]
        w=np.array([.4679139345726910,.3607615730481386,.1713244923791704])
        w=np.r_[w[::-1],w]
        pts=torch.tensor(np.stack(np.meshgrid(a,a,a,indexing="ij"),-1).reshape(-1,3))
        weights=torch.tensor(np.einsum("i,j,k->ijk",w,w,w).reshape(-1)/8)
        extent=units.new_tensor([1,1,.7])
        z=width/2+units*(extent-width)
        xyz=(z[:,None,:]+pts[None,:,:]*width/2).reshape(-1,3)
        return pl.strong(field,xyz).reshape(len(z),-1)@weights
    err=[]
    for h in (1.,.5,.25):
        width=units.new_tensor(pl.BOX)*h
        target=volume(width)
        err.append((pl.box_residual(field,units,widths=width.tolist()).flatten()-target).abs().max().item())
    print("Quadrature max. difference at 4,2,1 cells with simultaneous time refinement",err)
    assert err[0]<1e-7 and err[1]<err[0]/8 and err[2]<err[1]/8
    # Verify the box residual derivative wrt a trainable parameter.
    k=torch.tensor(.8,dtype=torch.float64,requires_grad=True)
    def loss(c):
        return (pl.T_SCALE*pl.box_residual(lambda z:c*field(z),units)).square().mean()
    ad=torch.autograd.grad(loss(k),k)[0]
    fd=(loss(.800001)-loss(.799999))/(2e-6)
    torch.testing.assert_close(ad,fd,rtol=1e-6,atol=1e-10)
    np.testing.assert_allclose(pl.T_SCALE, .19039927, rtol=1e-6)
    for seed in d.SEEDS:
        a,b=(pl.training_sites(torch.Generator().manual_seed(seed+20000)) for _ in range(2))
        assert len(a[0])==len(a[-1])*24==504
        for q,r in zip(a,b): torch.testing.assert_close(q,r,rtol=0,atol=0)
    rows=[plan(s)[1] for s in d.SEEDS]
    (OUT/"manifest.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    (OUT/"preflight.json").write_text(json.dumps(dict(box_widths=pl.BOX,scaled_time=pl.T_SCALE,
        quadrature_difference=err,autodiff=ad.item(),finite_difference=fd.item(),ai_use="OpenAI Codex"),indent=2),encoding="utf-8")
    print("PASS parameter derivative",ad.item(),fd.item(),"and matched run configuration")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["prepare","fit"])
    ap.add_argument("--seeds",type=int,nargs="+",choices=d.SEEDS,default=d.SEEDS)
    opt=ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if opt.mode=="prepare":
        prepare()
    else:
        assert read(OUT/"manifest.json")==[plan(s)[1] for s in d.SEEDS]
        with np.load(d.OUT/"reference.npz") as z: data=dict(z)
        device=torch.device("cpu")
        xyz=train.grid(data,device)
        for s in opt.seeds:
            row,item=plan(s)
            train.train(row,data,xyz,device,"tanh",study_run=item["path"])
