"""Paired HW2 training on a single, frozen inclined-film trajectory.

Examples, from the repository root (run design.py first):
    python hw2/train.py --groups mlp --seeds 17 --percent 100 10
    python hw2/train.py --activation silu --groups mlp conditions physics hybrid box
    python hw2/train.py --collect
"""
# AI use: OpenAI Codex helped implement the training and evaluation code.
import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
import numpy as np

try:
    import ujson
except ImportError:
    ujson = json

if __package__:
    from . import design as d
else:
    import design as d

ROOT = d.OUT
RUNS = d.output_dir() / "runs"
VIEW = d.VIEWER_FRAMES
TMAX = d.TRAIN_FRAMES[-1] / d.LAST_FRAME
NAMES = {"mlp": "MLP surface fitting", "conditions": "Data + IC/BC",
         "physics": "Physics only", "hybrid": "Data + physics",
         "box": "Data + physics (integral)", "improved": "Data + physics (adaptive weights)"}


class Field(nn.Module):
    def __init__(self, activation=d.DEFAULT_ACTIVATION):
        super().__init__()
        nonlinearity = {"silu": nn.SiLU, "tanh": nn.Tanh}[activation]
        self.net = nn.Sequential(nn.Linear(3, 128), nonlinearity(), nn.Linear(128, 128),
                                 nonlinearity(), nn.Linear(128, 1))
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        self.register_buffer("scale", torch.tensor([2., 2., 2. / TMAX], dtype=torch.float32))

    def forward(self, xyz):
        return self.net(xyz * self.scale - 1.)


def tag(row):
    return "{group}_p{percent}_t{observed_frames}_s{seed}".format(**row)


def plan():
    with (ROOT / "runs.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k in ("percent", "seed", "observed_frames", "updates", "labels", "ic_bc"):
            row[k] = int(row[k])
    return rows + [dict(r, group="box", residual="box", stage="fix")
                   for r in rows if r["group"] == "hybrid" and r["percent"] == 10]


def collect(activation=d.DEFAULT_ACTIVATION):
    """The per-run result file is the completion marker. Never include partial fits."""
    records = []
    for row in plan():
        result = d.output_dir(activation) / "runs" / tag(row) / "result.json"
        if result.is_file():
            cfg = json.loads(result.with_name("config.json").read_text(encoding="utf-8"))
            if cfg["activation"] != activation:
                raise ValueError(f"Unexpected activation in {result}")
            records.append(dict(json.loads(result.read_text(encoding="utf-8")), activation=activation))
    if records:
        dest = d.output_dir(activation) / "metrics.csv"
        with dest.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
        dest.with_suffix(".tmp").replace(dest)
    print(len(records), "complete fits", flush=True)


def tensors(data, row, device):
    """Index labels once. The physics-only optimizer never has a data batch."""
    xy, t = data["axis"], data["t"]
    train = d.TRAIN_FRAMES
    def points(ijk):
        k, j, i = ijk.T
        assert k.max() <= train[-1] and k.min() > 0
        coords = np.column_stack((xy[i], xy[j], t[k]))
        target = data["frames"][k, j, i][:, None]
        return tuple(torch.as_tensor(a, dtype=torch.float32, device=device) for a in (coords, target))
    v = data["val_idx"]
    val = points(np.column_stack((np.repeat(train, v.shape[1]), *np.divmod(v.ravel(), d.CFG["n"]))))
    if not row["labels"]:
        return None, val
    order = data["train_order"][d.SEEDS.index(row["seed"])]
    ids = d.observation_ids(order, row["percent"], row["observed_frames"])
    assert len(ids) == row["labels"]
    return points(ids), val


def grid(data, device):
    t, y, x = np.meshgrid(data["t"], data["axis"], data["axis"], indexing="ij")
    return torch.as_tensor(np.stack((x, y, t), -1), device=device, dtype=torch.float32)


@torch.no_grad()
def predict(net, xyz):
    stack = [net(batch) for batch in xyz.reshape(-1, 3).split(8192)]
    return torch.cat(stack).reshape(xyz.shape[:-1])


@torch.no_grad()
def full_error(net, xy):
    """Relative L2 and MSE on the complete set, for a single set of weights."""
    x, y = xy
    target = y[:, 0].double()
    error = predict(net, x).double() - target
    sse = error.square().sum()
    return (sse / target.square().sum()).sqrt().item(), (sse / len(x)).item()


def write_film(path, frames, row, step, activation):
    assert frames.shape == (41, 96, 96) and np.isfinite(frames).all()
    payload = dict(format="pde-playground/film-v1", solver=NAMES[row["group"]],
                   cfg=dict(d.CFG, custom=None), units=dict(length_m=.2, height_m=.004, time_s=10),
                   times_s=[k/4 for k in range(41)], training_end_s=7, seed=row["seed"],
                   labels=row["labels"], step=step, activation=activation,
                   ai_use="OpenAI Codex assisted with the model.",
                   frames=np.round(frames.reshape(41, -1).astype(float), 7).tolist())
    if row.get("omit"):
        payload["omit"] = row["omit"]
        payload["solver"] += " without " + row["omit"].upper()
    if "pde_weight" in row:
        payload["pde_weight"] = row["pde_weight"]
        payload["residual"] = row["residual"]
    path.write_text(ujson.dumps(payload), encoding="utf-8")
    assert path.stat().st_size < 32_000_000


def tip(h):
    wet = (h >= d.WET).any(axis=1)
    valid = wet.any(axis=1) & ~wet[:, 0] & ~wet[:, -1]
    n = wet.shape[1]
    return np.where(valid, 200 * (n - wet[:, ::-1].argmax(axis=1)) / n, np.nan)


def diagnostics(pred, data, path):
    ref = data["frames"]
    pred = pred.astype(float)
    relative = np.linalg.norm(pred-ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2))
    volume = np.abs(pred.mean((1, 2)) / ref[0].mean() - 1)
    negative = (pred < 0).mean((1, 2))
    negative_mass = -np.minimum(pred, 0).mean((1, 2)) / ref[0].mean()
    target, front = tip(ref), tip(pred)
    table = np.column_stack((data["times_s"], relative, volume, target, front, negative, negative_mass))
    np.savetxt(path, table, delimiter=",", comments="",
               header="time_s,rel_l2,volume_error,front_true_mm,front_pred_mm,negative_fraction,negative_volume_fraction")
    valid = np.isfinite(front)
    return dict(final_l2=relative[-1], max_volume_error=volume.max(),
                negative_fraction=negative.mean(), negative_mass=negative_mass.mean(),
                tip_valid_fraction=valid.mean(), tip_mae_mm=float(abs(front[valid]-target[valid]).mean())
                if valid.any() else None)


def finished(run, row, activation):
    """Only a matching final result may suppress a planned fit."""
    marker = run / "result.json"
    if not marker.is_file():
        return False
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    result = json.loads(marker.read_text(encoding="utf-8"))
    if (cfg["activation"] != activation or result.get("activation", "tanh") != activation
            or any(cfg.get(k) != v or result.get(k) != v for k, v in row.items())):
        raise ValueError(f"Incompatible finished fit at {run}")
    return True


def train(row, data, xyz, device, activation=d.DEFAULT_ACTIVATION, *, omit=None, part_a_30k=False, study_run=None):
    if part_a_30k:
        if (omit or row["group"] != "mlp" or row["percent"] not in d.FRACTIONS
                or row["stage"] != "main" or row["ic_bc"] or row["residual"] != "none"):
            raise ValueError("Part A convergence uses the data-only MLP.")
        row = dict(row, updates=30000)
        run = ROOT / "part_a_30k" / activation / "runs" / tag(row)
    elif study_run is not None:
        if omit or row["updates"] != 30000 or activation != "tanh":
            raise ValueError("Expected the Tanh 30k protocol")
        run = Path(study_run)
    elif omit is not None:
        if omit not in ("ic", "bc") or row["group"] != "hybrid" or row["percent"] != 10:
            raise ValueError("Only the 10% Hybrid diagnostic may omit IC or BC.")
        row = dict(row, omit=omit)
        run = ROOT / "loss_audit" / activation / ("without_" + omit) / tag(row)
    else:
        run = d.output_dir(activation) / "runs" / tag(row)
    if finished(run, row, activation):
        return
    if row["updates"] == 30000 and run.is_dir() and any(run.iterdir()):
        raise FileExistsError(f"Preserving incomplete or active 30k run at {run}. "
                              "Check the running job or archive its partial files before restarting.")
    run.mkdir(parents=True, exist_ok=True)
    print("START", activation, run.name, flush=True)
    seed = row["seed"]
    torch.manual_seed(seed)
    net = Field(activation).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=.001)
    nstep = row["updates"]
    batches = torch.Generator(device=device).manual_seed(seed + 10000)
    sites = torch.Generator(device=device).manual_seed(seed + 20000)
    trainset, (vx, vy) = tensors(data, row, device)
    view_xyz = xyz[::5]
    if row["ic_bc"]:
        if __package__:
            from .physics_loss import physics_terms
        else:
            from physics_loss import physics_terms
    with (run / "config.json").open("x" if nstep == 30000 else "w", encoding="utf-8") as config:
        json.dump(dict(**row, device=str(device),
            torch=torch.__version__, threads=torch.get_num_threads(), train_end_s=7,
            hidden=[128, 128], activation=activation, optimizer="Adam", scheduler="cosine",
            start_lr=.001, end_lr=.0001, batch_size=256, ai_use="OpenAI Codex"), config, indent=2)
    seconds = 0.
    elapsed = []
    vals = []
    params = list(net.parameters())
    adaptive = row.get("method") == "inverse_gradient_norm"
    weights = dict.fromkeys(("data", "ic", "bc", "pde"),1.0)
    fixed_pde = "pde_weight" in row
    if fixed_pde:
        assert not adaptive and not omit and study_run is not None and row["residual"] in ("strong","box")
        assert 0 < row["pde_weight"] < 1 and row["ic_bc"]
        weights["pde"] = row["pde_weight"]
    with (run / "history.csv").open("w", newline="") as log:
        keys = ("data", "ic", "bc", "pde")
        w = csv.writer(log)
        extra = ["train_rel_l2", "train_mse", "val_mse"] if part_a_30k else []
        if adaptive:
            extra = ["lambda_"+k for k in keys]
        w.writerow(["step", "loss", *keys, "val", "elapsed_s", "lr", *("grad_"+k for k in keys), *extra])
        if study_run is not None:
            torch.save(net.state_dict(), run / "model_0000.pt")
        if part_a_30k:
            torch.save(net.state_dict(), run / "model_0000.pt")
            train_rel, train_mse = full_error(net, trainset)
            val_rel, val_mse = full_error(net, (vx, vy))
            w.writerow([0, "", *[""]*4, val_rel, 0., .001, *[""]*4, train_rel, train_mse, val_mse])
            log.flush()
        for step in range(1, nstep+1):
            start = perf_counter()
            lr = .0001 + .00045 * (1. + math.cos(math.pi * (step-1) / (nstep-1)))
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            terms = {}
            if trainset is not None:
                x, y = trainset
                ids = torch.randint(len(x), (256,), generator=batches, device=device)
                terms["data"] = (net(x[ids])-y[ids]).square().mean()
            if row["ic_bc"]:
                terms.update(physics_terms(net, sites, device, torch.float32, row["residual"]))
                # Draw identical sites and remove only the specified summand.
                if omit is not None:
                    del terms[omit]
            loss = sum(weights[k]*v for k,v in terms.items()) if adaptive or fixed_pde else sum(terms.values())
            grads = {}
            if step % (100 if adaptive else 500) == 0:
                before = perf_counter()
                for k, term in terms.items():
                    parts = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
                    grads[k] = sum(p.square().sum().item() for p in parts if p is not None)**.5
                if not adaptive:
                    start += perf_counter() - before
            loss.backward()
            opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed.append(perf_counter()-start)
            seconds += elapsed[-1]
            if step % 100 == 0:
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(f"Nonfinite loss near update {step}")
                measured = [weights[k] for k in keys] if adaptive else []
                if part_a_30k:
                    train_rel, train_mse = full_error(net, trainset)
                    validation, val_mse = full_error(net, (vx, vy))
                    measured = [train_rel, train_mse, val_mse]
                else:
                    validation = (torch.linalg.vector_norm(predict(net, vx)-vy[:, 0]) /
                                  torch.linalg.vector_norm(vy)).item()
                vals.append(validation)
                w.writerow([step, loss.item(), *[terms[k].item() if k in terms else "" for k in keys],
                            validation, seconds, lr, *[grads.get(k, "") for k in keys], *measured])
                log.flush()
                if adaptive:
                    # Apply the new weights on the next 100-step block only.
                    # Unit mean, target floor .25; the 10% update suppresses batch noise.
                    inv = {k:1/(grads[k]+1.e-12) for k in keys}
                    total = sum(inv.values())
                    weights = {k:.9*weights[k]+.1*(.25+3*inv[k]/total) for k in keys}
                    assert abs(sum(weights.values())-4.) < 1e-10
            if step % 500 == 0:
                if step < nstep:
                    write_film(run / f"step_{step:04}.json", predict(net, view_xyz).cpu().numpy(), row, step, activation)
                torch.save(net.state_dict(), run / f"model_{step:04}.pt")
                if step % 1000 == 0:
                    print(run.name, step, "validation", round(validation, 5), "training_s", round(seconds, 2), flush=True)
    pred = predict(net, xyz).cpu().numpy()
    write_film(run / f"step_{nstep:04}.json", pred[VIEW], row, nstep, activation)
    np.savez(run / "prediction.npz", frames=pred, times_s=data["times_s"])
    scores = d.score_after_fit(pred, data)
    stats = diagnostics(pred, data, run / "diagnostics.csv")
    best = np.minimum.accumulate(vals)
    plateau = next((100*(j+1) for j in range(19, len(vals)) if best[j] > .99*best[j-10]), None)
    hit = next((100*(j+1) for j in range(2, len(vals)) if max(vals[j-2:j+1]) <= .10), None)
    result = dict(**row, activation=activation, **scores, **stats, val=vals[-1], elapsed_s=seconds,
                  median_ms=np.median(elapsed)*1000, plateau_step=plateau, target_step=hit)
    if part_a_30k:
        result.update(train_rel_l2=train_rel, train_mse=train_mse, val_mse=val_mse)
    temp = run / "result.tmp"
    temp.write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")
    temp.replace(run / "result.json")
    print("DONE", run.name, scores, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--activation", choices=d.ACTIVATIONS, default=d.DEFAULT_ACTIVATION)
    p.add_argument("--seeds", type=int, nargs="+", default=d.SEEDS, choices=d.SEEDS)
    p.add_argument("--groups", nargs="+", default=["mlp"], choices=NAMES)
    p.add_argument("--percent", nargs="+", type=int)
    p.add_argument("--stage", nargs="+", choices=["main","few","fix"], default=["main","few","fix"])
    p.add_argument("--device", default="cpu", choices=["cpu","cuda"])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--part-a-30k", action="store_true", help="Main data-only fits, --percent 1 3 10 30 100 (default 100).")
    p.add_argument("--omit", choices=("ic", "bc"), help="10%% Hybrid diagnostic only, stored separately.")
    args = p.parse_args()
    if args.percent is None:
        args.percent = [100] if args.part_a_30k else [100,10,0,30,3,1]
    if args.part_a_30k:
        if (args.omit or args.collect or args.groups != ["mlp"] or "main" not in args.stage
                or not set(args.percent) <= set(d.FRACTIONS)):
            p.error("--part-a-30k requires the main MLP experiment with --percent from 1, 3, 10, 30, 100.")
        args.stage = ["main"]
    if args.omit and (args.collect or args.groups != ["hybrid"] or args.percent != [10]):
        p.error("--omit requires --groups hybrid --percent 10, without --collect")
    if args.collect:
        collect(args.activation)
        return
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    rows = [r for r in plan() if r["seed"] in args.seeds and r["group"] in args.groups
            and r["percent"] in args.percent and r["stage"] in args.stage]
    if not rows:
        p.error("No matching planned fits.")
    with np.load(ROOT / "reference.npz") as npz:
        data = dict(npz)
    xyz = grid(data, device)
    for row in sorted(rows, key=lambda r: (r["stage"]!="main",args.percent.index(r["percent"]),
                                          args.groups.index(r["group"]),r["seed"])):
        train(row, data, xyz, device, args.activation, omit=args.omit, part_a_30k=args.part_a_30k)


if __name__ == "__main__":
    main()
