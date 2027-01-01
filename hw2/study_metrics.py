"""Recompute the study's signed-field metrics from NPZ, without training or model selection."""
# AI use: OpenAI Codex helped with code and analysis.
import argparse
import csv
import json
from pathlib import Path
import numpy as np
if __package__:
    from . import design as d
else:
    import design as d

BASE = d.OUT / "study30"
S = ("train_pct","val_pct","interp_pct","future_pct","freeze_pct","at7_pct","at10_pct",
     "ic_pct","volume_max_pct","negative_mass_pct","negative_cells_pct","wet_future_pct",
     "thin_share_pct","front_share_pct","wet_rmse_mm","thin_rmse_mm","gain_vs_freeze_pp",
     "val_improvement_last5k_pp","avg_exposures","elapsed_s","median_ms")


def save(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rel(p,h):
    return float(100*np.sqrt(np.sum((p-h)**2,dtype=np.float64)/np.sum(h**2,dtype=np.float64)))


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def metrics(data, item, timeline, histories):
    path=Path(item["path"])
    group, pct, seed=(item[k] for k in ("group","percent","seed"))
    r=read(path/"result.json")
    c=read(path/"config.json")
    for k,v in dict(updates=30000,activation="tanh",hidden=[128,128],percent=pct,
                    labels=pct*560,seed=seed,optimizer="Adam",batch_size=256,train_end_s=7,
                    start_lr=.001,end_lr=.0001,scheduler="cosine").items():
        assert c[k]==v,(path,k,c[k])
    assert r["updates"]==30000 and r["group"]==group
    key=dict(group=group,percent=pct,seed=seed)
    with np.load(path/"prediction.npz") as a:
        p=a["frames"].astype(np.float64)
        np.testing.assert_array_equal(a["times_s"],data["times_s"])
    h=data["frames"]
    assert p.shape==h.shape and np.isfinite(p).all()
    val,test=( (d.TRAIN_FRAMES[:,None],*np.divmod(data[k],96)) for k in ("val_idx","interp_idx") )
    order=data["train_order"][d.SEEDS.index(seed)]
    train=(d.TRAIN_FRAMES[:,None],*np.divmod(order[:,:4*pct],96))
    ep,eh=p[141:],h[141:]
    e=rel(ep,eh)
    fixed=rel(p[140],eh)
    wet=eh>=d.WET
    adj=[np.roll(wet,(j,i),axis=(1,2)) for j in (-1,0,1) for i in (-1,0,1)]
    front=np.logical_or.reduce(adj)&~np.logical_and.reduce(adj)
    e2=(ep-eh)**2
    with (path/"history.csv").open(encoding="utf-8-sig") as f:
        log=[row for row in csv.DictReader(f) if int(row["step"])>0]
    assert [int(q["step"]) for q in log]==list(range(100,30001,100))
    for q in log:
        histories.append(dict(**key,step=int(q["step"]),val_pct=100*float(q["val"]),
                              train_pct=100*float(q["train_rel_l2"]) if q.get("train_rel_l2") else "",
                              loss=q["loss"],data=q["data"],ic=q["ic"],bc=q["bc"],pde=q["pde"]))
    z=dict(**key,labels=560*pct,train_pct=rel(p[train],h[train]) if pct else None,
           val_pct=rel(p[val],h[val]),interp_pct=rel(p[test],h[test]),future_pct=e,freeze_pct=fixed,
           at7_pct=rel(p[140],h[140]),at10_pct=rel(p[200],h[200]),ic_pct=rel(p[0],h[0]),
           volume_max_pct=100*np.max(np.abs(p.sum((1,2))/h[0].sum()-1)),
           negative_mass_pct=100*np.maximum(-p,0).mean()/h[0].mean(),
           negative_cells_pct=100*np.mean(p<0),wet_future_pct=rel(ep[wet],eh[wet]),
           thin_share_pct=100*e2[~wet].sum()/e2.sum(),front_share_pct=100*e2[front].sum()/e2.sum(),
           wet_rmse_mm=4*np.sqrt(e2[wet].mean()),thin_rmse_mm=4*np.sqrt(e2[~wet].mean()),
           gain_vs_freeze_pp=fixed-e,val_improvement_last5k_pp=100*(float(log[-51]["val"])-float(log[-1]["val"])),
           avg_exposures=30000*256/(560*pct) if pct else None,
           elapsed_s=r["elapsed_s"],median_ms=r["median_ms"])
    for field,raw in [("interp_pct","interp"),("future_pct","future"),("val_pct","val"),
                      ("at10_pct","final_l2"),("volume_max_pct","max_volume_error")]:
        np.testing.assert_allclose(z[field],100*r[raw],rtol=3e-5)
    for k,t in enumerate(data["times_s"]):
        timeline.append(dict(**key,time_s=t,full_grid_pct=rel(p[k],h[k]),
                             freeze_pct=rel(p[140],h[k]) if k>=141 else None))
    return z


def grouped(rows,keys,names):
    groups={}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    for labels,block in groups.items():
        assert sorted(b["seed"] for b in block)==sorted(d.SEEDS),(labels,len(block))
        stats=dict(zip(keys,labels))
        for k in names:
            vals=[float(q[k]) for q in block if q[k] not in (None,"")]
            stats[k]=np.mean(vals) if vals else None
            stats[k+"_sd"]=np.std(vals,ddof=1) if vals else None
        yield stats


def effects(rows):
    cases={(r["group"],r["percent"],r["seed"]):r for r in rows}
    pairs=[("hybrid","mlp",p,p) for p in d.FRACTIONS]+[
        ("conditions","mlp",10,10),("hybrid","conditions",10,10),("mlp","mlp",10,100),
        ("improved","hybrid",10,10),("physics","mlp",0,10)]
    for left,right,p,q in pairs:
        for s in d.SEEDS:
            a,b=cases.get((left,p,s)),cases.get((right,q,s))
            if not a or not b:
                continue
            yield dict(comparison=f"{left}{p} - {right}{q}",seed=s,
                       **{k+"_pp":a[k+"_pct"]-b[k+"_pct"] for k in ("val","interp","future","at10","freeze")})


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--partial",action="store_true")
    opts=ap.parse_args()
    inp=read(BASE/"manifest.json")
    out=BASE/("interim" if opts.partial else "results")
    out.mkdir(exist_ok=True)
    with np.load(d.OUT/"reference.npz") as f:
        data=dict(f)
    done=[x for x in inp if (Path(x["path"])/"result.json").is_file()]
    if opts.partial:
        done=[x for x in done if sum((v["group"],v["percent"])==(x["group"],x["percent"]) for v in done)==3]
    else:
        assert len(done)==len(inp) and len(done) in (36,39)
    timeline,histories=[],[]
    rows=[metrics(data,case,timeline,histories) for case in done]
    ag=list(grouped(rows,["group","percent"],S))
    save(out/"by_seed.csv",rows)
    save(out/"summary.csv",ag)
    save(out/"time_by_seed.csv",timeline)
    save(out/"time_summary.csv",list(grouped(timeline,["group","percent","time_s"],["full_grid_pct","freeze_pct"])))
    save(out/"learning.csv",histories)
    save(out/"learning_summary.csv",list(grouped(histories,["group","percent","step"],["train_pct","val_pct"])))
    diff=list(effects(rows))
    save(out/"paired.csv",diff)
    save(out/"paired_summary.csv",list(grouped(diff,["comparison"],list(diff[0])[2:])))
    print("group pct train val interp future held7 at10")
    for r in ag:
        print(r["group"],r["percent"],*(round(r[k],3) if r[k] is not None else "--" for k in S[:5]+("at10_pct",)))


if __name__=="__main__":
    main()
