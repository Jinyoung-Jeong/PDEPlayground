"""Probe both residuals on the SAME frozen Data+IC+BC weights.
Only a local directional derivative of interior height. No optimizer steps or training.
AI use: OpenAI Codex helped implement this check and cross-validation.
"""
from c30grad import gradient_terms, vector, cosine, probes, Field, tensors, pl, config
from integral_eval import DATA, B, TRAIN_FRAMES, load, masks, grouped, MM
from train import grid
from pathlib import Path
import torch
import numpy as np
import pandas as pd
D=B/"weights"
def main():
    torch.set_num_threads(1)
    with np.load(DATA/"reference.npz") as f:data=dict(f)
    good=masks(data["frames"])["wet_interior"]
    m=np.zeros_like(good)
    m[TRAIN_FRAMES[:,None],*np.divmod(data["interp_idx"],96)]=True
    m &= good
    xyz=grid(data,"cpu")[torch.from_numpy(m)]
    ref=data["frames"][m].mean()
    sites=probes(data)
    boxes=torch.rand(672,3,generator=torch.Generator().manual_seed(85903))
    net=Field("tanh").eval()
    rows=[]
    for r in load(D/"manifest.json"):
        if r["group"]!="conditions":continue
        path=Path(r["path"])
        obs,_=tensors(data,config(path,r["group"],r["seed"]),"cpu")
        for k in range(15500,30001,500):
            net.load_state_dict(torch.load(path/f"model_{k:04}.pt",map_location="cpu",weights_only=True))
            _,g=gradient_terms(net,obs,sites,return_vectors=True)
            net.zero_grad(set_to_none=True)
            for chunk in boxes.split(42):
                ((pl.T_SCALE*pl.box_residual(net,chunk))**2).sum().div(len(boxes)).backward()
            g["box"]=vector(net)
            net.zero_grad(set_to_none=True)
            h=MM*net(xyz).mean()
            h.backward()
            grad_h=vector(net)
            row=dict(seed=r["seed"],step=k,bias_mm=h.item()-MM*ref,cos_forms=cosine(g["pde"],g["box"]))
            for term,v in [("data",g["data"]),("icbc",g["ic"]+g["bc"]),("strong",g["pde"]),("box",g["box"])]:
                # For small eta > 0, change in H(theta - eta*v) / eta = -grad H dot v.
                row["dir_"+term]=-float(grad_h@v)
                row["cos_"+term]=-cosine(grad_h,v)
                row["lowers_"+term]=int(row["dir_"+term]<0)
                row["vs_data_"+term]=cosine(g["data"],v)
            if k==30000:
                # Centered differences in parameter space; evaluate in float64 for stability.
                test=Field("tanh").double().eval()
                test.load_state_dict(net.state_dict())
                theta=torch.nn.utils.parameters_to_vector(test.parameters()).detach().clone()
                with torch.no_grad():
                    for term,v in [("strong",g["pde"]),("box",g["box"])]:
                        def value(a):
                            torch.nn.utils.vector_to_parameters(theta-a*v/v.norm(),test.parameters())
                            return MM*test(xyz.double()).mean().item()
                        fd=(value(1e-6)-value(-1e-6))*v.norm().item()/2e-6
                        np.testing.assert_allclose(fd,row["dir_"+term],rtol=1e-4,atol=1e-7)
            rows.append(row)
    df=pd.DataFrame(rows)
    assert len(df)==90
    summary=df.drop(columns="step").groupby("seed").mean().reset_index()
    out=summary.drop(columns="seed")
    avg=pd.DataFrame([{**out.mean().to_dict(),**out.std().add_suffix("_sd").to_dict()}])
    for name,table in [("probes",df),("by_seed",summary),("summary",avg)]:
        table.to_csv(D/("direction_"+name+".csv"),index=False,encoding="utf-8-sig",float_format="%.12g")
    print("Interior probes",len(xyz),"frozen checkpoints",len(rows))
    print(summary[["seed","cos_forms","lowers_data","lowers_strong","lowers_box","cos_strong","cos_box"]].to_string(index=False))
    print("Verified six final directional derivatives by finite differences.")
if __name__=="__main__": main()
