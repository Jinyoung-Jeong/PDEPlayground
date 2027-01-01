"""Loss competition at fixed post-update checkpoints, independent of minibatch noise.
OpenAI Codex assisted with implementation and analysis.
"""
import os
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
from itertools import combinations
import json
from pathlib import Path
import torch
import numpy as np
import pandas as pd

from c30data import OUT, STEPS, config, d, runs, save
from train import Field, tensors
import physics_loss as pl


def probes(data):
    # Repeat the earlier audit's PDE probes for direct comparison at 3k intervals.
    colloc = torch.rand(16384, 3, generator=torch.Generator().manual_seed(95832))
    colloc[:, 2] *= pl.T_END
    side = torch.rand(1024, 2, generator=torch.Generator().manual_seed(95833))
    side[:, 1] *= pl.T_END
    # Evaluate the analytic IC at every cell center, in training precision.
    axis = torch.as_tensor(data["axis"], dtype=torch.float32)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    ic = torch.stack([x, y, torch.zeros_like(x)], -1).reshape(-1, 3)
    h0 = (1 - ((x - .30)**2 + (y - .50)**2) / pl.R**2).clamp_min(0).pow(1/3).reshape(-1, 1)
    return colloc, side, ic, h0


def vector(net):
    return torch.cat([p.grad.flatten() for p in net.parameters()]).double()


def cosine(u, v):
    return float((u @ v) / (u.norm() * v.norm()))


def gradient_terms(net, observed, sites, *, return_vectors=False):
    x, y = observed
    colloc, side, ic, h0 = sites
    losses, grads = {}, {}
    for key, term in (("data", lambda: (net(x) - y).square().mean()),
                      ("ic", lambda: (net(ic) - h0).square().mean()),
                      ("bc", lambda: pl.periodic_loss(net, side))):
        net.zero_grad(set_to_none=True)
        value = term()
        value.backward()
        losses[key], grads[key] = value.item(), vector(net)
    net.zero_grad(set_to_none=True)
    losses["pde"] = 0.
    for xyz in colloc.split(1024):
        value = (pl.T_SCALE * pl.strong(net, xyz)).square().sum() / len(colloc)
        value.backward()
        losses["pde"] += value.item()
    grads["pde"] = vector(net)
    total = sum(grads.values())
    norms = {"g_" + k: float(g.norm()) for k, g in grads.items()}
    angles = {"cos_" + a + "_" + b: cosine(grads[a], grads[b]) for a, b in combinations(grads, 2)}
    net.zero_grad(set_to_none=True)
    record = dict(**losses, **norms, **angles, pde_to_data=norms["g_pde"] / norms["g_data"],
                cancellation_ratio=float(total.norm()) / sum(norms.values()),
                cos_data_total=cosine(grads["data"], total), cos_pde_total=cosine(grads["pde"], total),
                opposite=int(angles["cos_data_pde"] < 0))
    return (record, grads) if return_vectors else record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--group", choices=["hybrid", "improved"], default="hybrid",
                     help="Use raw unweighted loss terms for either trained model.")
    group = cli.parse_args().group
    prefix = "" if group == "hybrid" else "improved_"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if group == "hybrid":
        paths = runs()
    else:
        items = json.loads((OUT.parent / "improvement.json").read_text(encoding="utf-8"))
        paths = {(row["group"], row["seed"]): Path(row["path"]) for row in items}
    for seed in d.SEEDS:
        assert (paths[group, seed] / "result.json").exists(), f"Missing {group} seed {seed}"
    with np.load(d.OUT / "reference.npz") as z:
        data = dict(z)
    sites = probes(data)
    net = Field("tanh").eval()
    records, logged = [], []
    for seed in d.SEEDS:
        run = paths[group, seed]
        obs, _ = tensors(data, config(run, group, seed), "cpu")
        logs = pd.read_csv(run / "history.csv")
        for step in STEPS:
            net.load_state_dict(torch.load(run / f"model_{step:04}.pt", map_location="cpu", weights_only=True))
            records.append(dict(seed=seed, step=step, **gradient_terms(net, obs, sites)))
        tail = [x for x in records if x["seed"] == seed and x["step"] > 15000]
        print(seed, "negative in 2nd half", sum(x["opposite"] for x in tail), "/30", records[-1], flush=True)
        logged.append(logs.assign(seed=seed))
    df = save(prefix + "gradient_fixed", records, ["step"])
    save(prefix + "loss_logged", pd.concat(logged, ignore_index=True), ["step"])
    phases = []
    for seed, frame in df.groupby("seed"):
        for label, start, stop in [("early", 0, 15000), ("late", 15000, 30000),
                                   ("last5k", 25000, 30000), ("all", 0, 30000)]:
            f = frame[(frame.step > start) & (frame.step <= stop)]
            phases.append(dict(seed=seed, phase=label, n_steps=len(f), n_negative=f.opposite.sum(),
                               negative_rate=f.opposite.mean(), mean_cos=f.cos_data_pde.mean(),
                               median_cos=f.cos_data_pde.median(), median_ratio=f.pde_to_data.median(),
                               median_cancellation=f.cancellation_ratio.median(),
                               total_against_data=(f.cos_data_total < 0).mean(),
                               **{k: f[k].median() for k in ("g_data","g_ic","g_bc","g_pde")}))
    save(prefix + "gradient_phases", phases, ["phase"])


if __name__ == "__main__":
    main()
