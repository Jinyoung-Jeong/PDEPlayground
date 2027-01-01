"""Run the preregistered 10% experiment chosen after baseline diagnosis."""
# AI use: OpenAI Codex assisted with this gradient-norm reweighting experiment.
import argparse
import json
from pathlib import Path
import numpy as np
import torch
if __package__:
    from . import train, design as d, study30 as st
else:
    import train
    import design as d
    import study30 as st


def configuration(seed):
    row, = [x for x in train.plan() if x["group"]=="hybrid" and x["percent"]==10 and x["seed"]==seed]
    return dict(row,group="improved",updates=30000,method="inverse_gradient_norm",
                weight_period=100,weight_ema=.9,weight_floor=.25,weight_eps=1.e-12)


def item(seed):
    directory=st.BASE/"runs"/train.tag(configuration(seed))
    return dict(group="improved",percent=10,seed=seed,path=str(directory),films=str(directory),source="adaptive")


def register():
    st.BASE.mkdir(parents=True,exist_ok=True)
    path=st.BASE/"improvement.json"
    path.write_text(json.dumps([item(s) for s in d.SEEDS],indent=2),encoding="utf-8")
    st.manifest()


def audit(seed):
    path=Path(item(seed)["path"])
    log=np.genfromtxt(path/"history.csv",delimiter=",",names=True)
    np.testing.assert_array_equal(log["step"],np.arange(100,30001,100))
    w=np.ones(4)
    for r in log:
        keys=("data","ic","bc","pde")
        losses=np.array([r[k] for k in keys])
        lam=np.array([r["lambda_"+k] for k in keys])
        np.testing.assert_allclose(lam,w,rtol=1e-9)
        assert lam.min()>=.25 and abs(lam.sum()-4)<1e-9
        np.testing.assert_allclose(np.sum(lam*losses),r["loss"],rtol=1e-6)
        inv=1./(np.array([r["grad_"+k] for k in keys])+1e-12)
        w=.9*w+.1*(.25+3*inv/inv.sum())
    root=d.OUT/"part_a_30k"/"tanh"/"runs"/f"mlp_p10_t140_s{seed}"
    torch.testing.assert_close(*(torch.load(f/"model_0000.pt",map_location="cpu",weights_only=True)
                                 for f in (path,root)),atol=0,rtol=0)
    print("PASS initialization, weights and logged total",seed,lam)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("register","fit","audit"))
    parser.add_argument("--seeds",type=int,nargs="+",choices=d.SEEDS,default=d.SEEDS)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.mode=="register":
        register()
    else:
        if args.mode=="fit":
            with np.load(d.OUT/"reference.npz") as f:
                data=dict(f)
            device=torch.device("cpu")
            grid=train.grid(data,device)
        for seed in args.seeds:
            if args.mode=="fit":
                train.train(configuration(seed),data,grid,device,"tanh",study_run=item(seed)["path"])
            audit(seed)
