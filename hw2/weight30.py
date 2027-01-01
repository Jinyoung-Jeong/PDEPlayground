"""Paired residual-weight sensitivity, with the original three anchor conditions.
AI use: OpenAI Codex assisted with implementation and testing.
"""
import argparse
import json
import numpy as np
import torch
from pathlib import Path
import design as d
import train

B=d.OUT/"study30"
D=B/"weights"
NEW=(.1,.25,.5)
def read(f):
    return json.loads(f.read_text(encoding="utf-8"))

def plans():
    originals=read(B/"manifest.json")+read(B/"integral"/"manifest.json")
    for seed in d.SEEDS:
        ref,=[a for a in originals if a["group"]=="hybrid" and a["percent"]==10 and a["seed"]==seed]
        base=read(Path(ref["path"])/"config.json")
        for group,kind,w in (("conditions","none",0.),("hybrid","strong",1.),("box","box",1.)):
            old,=[a for a in originals if a["group"]==group and a["percent"]==10 and a["seed"]==seed]
            root=Path(old["path"])
            c=read(root/"config.json")
            assert c==dict(base,group=group,residual=kind)
            result=read(root/"result.json")
            assert result["updates"]==30000 and result["seed"]==seed and result["residual"]==kind
            assert all((root/f"model_{k:04}.pt").exists() for k in range(500,30001,500))
            assert (root/"prediction.npz").is_file()
            yield dict(old,residual=kind,pde_weight=w)
        for kind in ("strong","box"):
            for w in NEW:
                group=f"{kind}_w{round(100*w):02}"
                path=D/"runs"/f"{group}_p10_t140_s{seed}"
                yield dict(group=group,percent=10,seed=seed,path=str(path),films=str(path),source="weights",
                           residual=kind,pde_weight=w)

def config(item):
    ref,=[r for r in train.plan() if r["group"]=="hybrid" and r["percent"]==10 and r["seed"]==item["seed"]]
    return dict(ref,updates=30000,group=item["group"],residual=item["residual"],pde_weight=item["pde_weight"])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["prepare","fit"])
    ap.add_argument("--kind",choices=["strong","box"],default="strong")
    ap.add_argument("--weight",type=float,nargs="+",choices=NEW,default=NEW)
    ap.add_argument("--seed",type=int,nargs="+",choices=d.SEEDS,default=d.SEEDS)
    opt=ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if opt.mode=="prepare":
        D.mkdir(exist_ok=True)
        plan=list(plans())
        assert len(plan)==27
        (D/"manifest.json").write_text(json.dumps(plan,indent=2),encoding="utf-8")
        print("PASS 9 original anchors, 9 new Strong and 9 matched Integral plans")
        return
    items=read(D/"manifest.json")
    with np.load(d.OUT/"reference.npz") as z:data=dict(z)
    device=torch.device("cpu")
    xyz=train.grid(data,device)
    for row in items:
        if (row["source"]=="weights" and row["residual"]==opt.kind and row["seed"] in opt.seed
                 and row["pde_weight"] in opt.weight):
            train.NAMES[row["group"]]=f"Data + physics ({opt.kind}, PDE weight {row['pde_weight']:g})"
            train.train(config(row),data,xyz,device,"tanh",study_run=row["path"])

if __name__=="__main__":
    main()
