"""Verify the Integral fits and compute fixed-probe loss and gradient diagnostics.
OpenAI Codex assisted with the code and tests. Never changes training artifacts.
"""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch
import pandas as pd
from c30grad import probes, vector, cosine
from integral30 import B,OUT,read,plan,train,d,pl

def graded(net,obs,sites,boxes):
    x,y=obs
    _,side,ic,h0=sites
    loss={}
    g={}
    for k,v in [("data",lambda:(net(x)-y).square().mean()),
                ("ic",lambda:(net(ic)-h0).square().mean()),
                ("bc",lambda:pl.periodic_loss(net,side))]:
        net.zero_grad(set_to_none=True)
        term=v()
        term.backward()
        loss[k]=float(term.item())
        g[k]=vector(net)
    net.zero_grad(set_to_none=True)
    loss["pde"]=0.
    for chunk in boxes.split(42):
        term=(pl.T_SCALE*pl.box_residual(net,chunk)).square().sum()/len(boxes)
        term.backward()
        loss["pde"]+=term.item()
    g["pde"]=vector(net)
    net.zero_grad(set_to_none=True)
    return dict(**loss,**{"g_"+k:v.norm().item() for k,v in g.items()},
                cos_data_pde=cosine(g["data"],g["pde"]),cos_data_total=cosine(g["data"],sum(g.values())))


def verify(seed,wait=False):
    torch.set_num_threads(1)
    with np.load(d.OUT/"reference.npz") as f: data=dict(f)
    grid=train.grid(data,"cpu")
    row,it=plan(seed)
    run=Path(it["path"])
    def wait_for(f):
        deadline=time.monotonic()+900
        while wait and not f.is_file() and time.monotonic()<deadline:time.sleep(2)
        assert f.is_file(),f
    cfg=read(run/"config.json")
    old,=[r for r in read(B/"manifest.json") if r["seed"]==seed and r["percent"]==10 and r["group"]=="hybrid"]
    strong=read(Path(old["path"])/"config.json")
    assert set(cfg)==set(strong)
    assert {q for q in cfg if cfg[q]!=strong[q]}=={"residual","group"}
    torch.manual_seed(seed)
    model=train.Field("tanh").eval()
    def state(step):
        return torch.load(run/f"model_{step:04}.pt",map_location="cpu",weights_only=True)
    torch.testing.assert_close(model.state_dict(),state(0),rtol=0,atol=0)
    checkpath=d.OUT/"part_a_30k"/"tanh"/"runs"/f"mlp_p10_t140_s{seed}"/"model_0000.pt"
    torch.testing.assert_close(state(0),torch.load(checkpath,weights_only=True,map_location="cpu"),rtol=0,atol=0)
    obs,val=train.tensors(data,cfg,"cpu")
    fixed=probes(data)
    boxes=torch.rand(672,3,generator=torch.Generator().manual_seed(85903))
    records=[]
    for k in range(500,30001,500):
        # A completed later JSON or the final marker is the read barrier for non-atomic PT writes.
        wait_for(run/(f"step_{k+500:04}.json" if k<29500 else "result.json"))
        model.load_state_dict(state(k))
        v=graded(model,obs,fixed,boxes)
        assert np.isfinite(list(v.values())).all()
        payload=read(run/f"step_{k:04}.json")
        assert payload["seed"]==seed and payload["step"]==k and payload["labels"]==5600
        assert payload["solver"]==train.NAMES["box"]
        frames=np.array(payload["frames"]).reshape(41,96,96)
        assert np.isfinite(frames).all()
        np.testing.assert_array_equal(payload["times_s"],np.arange(41)*.25)
        # The 7s snapshot follows the exact prediction batching; check all values at this time.
        xyz=grid[140].reshape(-1,3)
        check=train.predict(model,xyz).reshape(96,96).numpy()
        np.testing.assert_allclose(check,frames[28],atol=2e-6)
        records.append(dict(seed=seed,step=k,**v))
        if k%5000==0:print("verified",seed,k,flush=True)
    wait_for(run/"result.json")
    frame=pd.read_csv(run/"history.csv")
    np.testing.assert_array_equal(frame.step,np.arange(100,30001,100))
    assert np.isfinite(frame[["loss","data","pde","ic","bc","val","lr"]]).all().all()
    np.testing.assert_allclose(frame.loss,frame[["data","ic","bc","pde"]].sum(axis=1),rtol=2e-6)
    np.testing.assert_allclose(frame.lr,.0001+.00045*(1+np.cos(np.pi*(frame.step-1)/29999)))
    assert np.isfinite(frame[frame.step%500==0][["grad_data","grad_ic","grad_bc","grad_pde"]]).all().all()
    np.testing.assert_allclose(train.full_error(model,val)[0],frame.val.iloc[-1],rtol=2e-5)
    with np.load(run/"prediction.npz") as f:
        np.testing.assert_allclose(train.predict(model,grid).numpy(),f["frames"],atol=2e-6)
        np.testing.assert_allclose(frames,f["frames"][::5],atol=1.e-7)
    pd.DataFrame(records).to_csv(OUT/f"probe_s{seed}.csv",index=False)
    print("PASS 60 checkpoints and films, 300 logs, full predictions",seed)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seeds",type=int,nargs="+",default=d.SEEDS,choices=d.SEEDS)
    ap.add_argument("--wait",action="store_true")
    args=ap.parse_args()
    for seed in args.seeds:verify(seed,args.wait)
