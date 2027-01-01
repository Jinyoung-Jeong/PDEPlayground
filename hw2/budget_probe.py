"""Read-only full-data, held-out and physics gradients for every fixed Hybrid checkpoint.
OpenAI Codex assisted with programming, analysis and verification.
"""
import os
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[var]="1"

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from c30grad import probes, vector, cosine, gradient_terms
from train import Field, tensors
import design as d

ROOT=d.OUT/"study30"
OUT=ROOT/"budget_diagnostics"
STEPS=list(range(500,30001,500))


def measure(net,train,val,sites):
    rec,grads=gradient_terms(net,train,sites,return_vectors=True)
    x,y=val
    assert len(x)==140000
    val_loss=0.
    net.zero_grad(set_to_none=True)
    for xx,yy in zip(x.split(8192),y.split(8192)):
        v=(net(xx)-yy).square().sum()/len(x)
        val_loss+=v.item()
        v.backward()
    gv=vector(net)
    net.zero_grad(set_to_none=True)
    gd=grads["data"]
    gp=grads["pde"]+grads["ic"]+grads["bc"]
    gt=gp+gd
    rec.update(val=val_loss,val_rel=100*np.sqrt(val_loss/y.double().square().mean().item()),
               train_rel=100*np.sqrt(rec["data"]/train[1].double().square().mean().item()),
               physics=rec["ic"]+rec["bc"]+rec["pde"],
               g_phys=float(gp.norm()),g_total=float(gt.norm()),g_val=float(gv.norm()),
               phys_to_data=float(gp.norm()/gd.norm()),cos_data_phys=cosine(gd,gp),
               cos_val_total=cosine(gv,gt),cos_val_phys=cosine(gv,gp),
               phys_larger=int(gp.norm()>gd.norm()))
    for key,g in grads.items():
        rec["cos_val_"+key]=cosine(gv,g)
        rec["data_proj_"+key]=float(gd@g/(gd@gd))
    # Local slope of training MSE along -(g_D + a*g_phys), relative to -g_D.
    # This is a counterfactual first-order calculation at frozen weights, not Adam.
    rec["data_slope"]=float(gd@gt/(gd@gd))
    rec["val_slope"]=float(gv@gt/(gv@gv))
    for alpha in (.1,.25,.5,1.):
        g=gd+alpha*gp
        rec["against_data_x"+str(int(alpha*100))]=int(gd@g<0)
        rec["against_val_x"+str(int(alpha*100))]=int(gv@g<0)
    np.testing.assert_allclose(rec["data_slope"],1+rec["phys_to_data"]*rec["cos_data_phys"],atol=1e-9)
    np.testing.assert_allclose(rec["cos_data_total"],cosine(gd,gt),atol=1e-9)
    return rec


def process(pct,data,cases):
    net=Field("tanh").eval()
    sites=probes(data)
    records=[]
    for seed in d.SEEDS:
        case=cases["hybrid",pct,seed]
        path=Path(case["path"])
        cfg=json.loads((path/"config.json").read_text(encoding="utf-8"))
        expected=dict(percent=pct,seed=seed,group="hybrid",labels=pct*560,updates=30000,activation="tanh",residual="strong",ic_bc=1,hidden=[128,128])
        assert all(cfg[k]==v for k,v in expected.items()) and "method" not in cfg
        obs,val=tensors(data,cfg,"cpu")
        log=pd.read_csv(path/"history.csv").set_index("step")
        mlp=pd.read_csv(Path(cases["mlp",pct,seed]["path"])/"history.csv").set_index("step")
        prior=None
        for step in STEPS:
            net.load_state_dict(torch.load(path/f"model_{step:04}.pt",map_location="cpu",weights_only=True))
            rec=measure(net,obs,val,sites)
            np.testing.assert_allclose(rec["val_rel"],100*log.loc[step,"val"],rtol=2.e-5)
            rec["mlp_data"]=float(mlp.loc[step,"train_mse"])
            rec["mlp_train_rel"]=100*float(mlp.loc[step,"train_rel_l2"])
            rec["mlp_val_rel"]=100*float(mlp.loc[step,"val"])
            rec["mlp_val"]=float(mlp.loc[step,"val_mse"])
            rec.update(percent=pct,seed=seed,step=step)
            if prior is not None:
                for name in ("data","val","physics","pde","ic","bc"):
                    prior[name+"_next_diff"]=rec[name]-prior[name]
            records.append(rec)
            prior=rec
        print(pct,seed,"fixed probes and full validation verified",flush=True)
    df=pd.DataFrame(records)
    if pct==10:
        prev=pd.read_csv(ROOT/"diagnosis"/"gradient_fixed.csv")
        check=df.set_index(["seed","step"])
        prev=prev.set_index(["seed","step"])
        np.testing.assert_allclose(check.loc[prev.index,prev.columns],prev,rtol=2e-6,atol=1e-8)
        print("All 180 previous probes agree")
    df.to_csv(OUT/f"probe_p{pct}.csv",index=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--percent",nargs="+",type=int,choices=d.FRACTIONS,default=d.FRACTIONS)
    opts=ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    with np.load(d.OUT/"reference.npz") as z:
        data=dict(z)
    items=json.loads((ROOT/"manifest.json").read_text(encoding="utf-8"))
    cases={(x["group"],x["percent"],x["seed"]):x for x in items}
    for p in opts.percent:
        process(p,data,cases)
