"""Index or fit all 36 matched 30k runs, with optional earlier local results.

In a fresh checkout run design.py, then study30.py manifest and study30.py fit.
Only existing review runs require study30.py restore.
"""
# AI use: OpenAI Codex assisted with orchestration, recovery and validation.
from pathlib import Path
import argparse
import json
import shutil
import numpy as np

if __package__:
    from . import design as d
else:
    import design as d

BASE = d.OUT / "study30"
REVIEW = d.ROOT.parent / "HW2_review" / "matched_30k" / "runs"
A = d.OUT / "part_a_30k" / "tanh" / "runs"


def cases():
    for group, budgets in (("mlp",d.FRACTIONS),("hybrid",d.FRACTIONS),("physics",[0]),("conditions",[10])):
        for pct in budgets:
            for seed in d.SEEDS:
                tag = f"{group}_p{pct}_t{140 if pct else 0}_s{seed}"
                # A clean checkout has neither Part A outputs nor the optional
                # sibling directory. Keep every new run inside the repository.
                path = (A if group=="mlp" else BASE/"runs") / tag
                source = "study"
                review_case = group in ("physics","conditions") or (group=="hybrid" and pct==10)
                if review_case and not path.exists() and (REVIEW/tag/"result.json").is_file():
                    path, source = REVIEW/tag, "review"
                if group=="mlp" and pct in (10,100) and (path/"result.json").is_file():
                    result = json.loads((path/"result.json").read_text(encoding="utf-8"))
                    source = result.get("source", "part_a")
                yield dict(group=group, percent=pct, seed=seed, path=str(path),
                           films=str(BASE/"restored"/tag if source=="review" else path),
                           source=source)


def manifest():
    BASE.mkdir(exist_ok=True, parents=True)
    rows = list(cases())
    if (BASE/"improvement.json").is_file():
        rows.extend(json.loads((BASE/"improvement.json").read_text(encoding="utf-8")))
    (BASE/"manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for r in rows:
        print(Path(r["path"]).name, r["source"], (Path(r["path"])/"result.json").is_file())


def execute(opts):
    import torch
    if __package__:
        from . import train
    else:
        import train
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with np.load(d.OUT / "reference.npz") as z:
        data = dict(z)
    device = torch.device("cpu")
    xyz = train.grid(data,device)
    rows = {train.tag(r):dict(r,updates=30000) for r in train.plan() if r["stage"]=="main"}
    for item in cases():
        if item["seed"] not in opts.seeds or item["group"] not in opts.groups or item["percent"] not in opts.percent:
            continue
        path = Path(item["path"])
        row = rows[path.name]
        if opts.mode=="fit":
            if train.finished(path, row, "tanh"):
                print("SKIP", path.name, item["source"], flush=True)
                continue
            if item["source"] != "study":
                raise FileNotFoundError(f"Earlier result disappeared: {path}")
            mlp = item["group"]=="mlp"
            if mlp:
                row = dict(row, source="study")
            train.train(row,data,xyz,device,"tanh",part_a_30k=mlp,study_run=None if mlp else path)
        elif opts.mode=="restore" and item["source"]=="review":
            dest = Path(item["films"])
            dest.mkdir(parents=True,exist_ok=True)
            net = train.Field("tanh").eval()
            cfg = json.loads((path/"config.json").read_text(encoding="utf-8"))
            assert all(cfg[k]==v for k,v in row.items()) and cfg["activation"]=="tanh"
            records=[]
            for step in range(500,30001,500):
                name=f"step_{step:04d}.json"
                target=dest/name
                src=path/name
                pt=path/f"model_{step:04d}.pt"
                if src.exists():
                    if not target.exists():
                        shutil.copyfile(src,target)
                    assert target.read_bytes()==src.read_bytes()
                elif not target.exists():
                    net.load_state_dict(torch.load(pt,weights_only=True,map_location="cpu"))
                    tmp=target.with_suffix(".tmp")
                    train.write_film(tmp,train.predict(net,xyz[train.VIEW]).numpy(),row,step,"tanh")
                    tmp.replace(target)
                records.append(dict(step=step,file=name,origin="original" if src.exists() else "restored_posthoc",checkpoint=pt.name))
            provenance = dest/"provenance.json"
            if provenance.exists():
                assert json.loads(provenance.read_text(encoding="utf-8")) == records
            else:
                provenance.write_text(json.dumps(records,indent=2), encoding="utf-8")
            print("Recovered",path.name,len(records),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("manifest","fit","restore"))
    groups = ("hybrid","mlp","physics","conditions")
    p.add_argument("--percent",type=int,nargs="+",choices=[0,*d.FRACTIONS],default=[0,*d.FRACTIONS])
    p.add_argument("--groups",nargs="+",choices=groups,default=groups)
    p.add_argument("--seeds",type=int,nargs="+",choices=d.SEEDS,default=d.SEEDS)
    args=p.parse_args()
    if args.mode=="manifest":
        manifest()
    else:
        execute(args)
