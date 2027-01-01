"""Paired CPU timing on frozen baseline weights. No model saves.

Run from PDEPlayground/ with python -B hw2/c30bench.py and again with --update.
The second protocol adds sampling and Adam at zero learning rate to preserve weights.
OpenAI Codex assisted with implementation and analysis.
"""
import os
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import csv
import json
import platform
from time import perf_counter_ns
import torch
import numpy as np

from c30data import OUT, d, runs
from train import Field, tensors
from physics_loss import training_sites, periodic_loss, strong, T_SCALE

STEPS = 30000
WARMUP, REPEATS = 10, 60
MODES = ("data", "conditions", "extra_values", "strong")


def measure(net, mode, batch, opt=None):
    """Time either the loss and gradients or a full frozen update."""
    if opt is None:
        x, y, colloc, sides, ic, target = batch
        start = perf_counter_ns()
        net.zero_grad(set_to_none=True)
    else:
        x, y, g = batch
        start = perf_counter_ns()
        opt.zero_grad(set_to_none=True)
        idx = torch.randint(len(x), (256,), generator=g)
        x, y = x[idx], y[idx]
        if mode != "data":
            colloc, sides, ic, target, _ = training_sites(g)
    loss = (net(x) - y).square().mean()
    if mode != "data":
        loss = loss + (net(ic) - target).square().mean() + periodic_loss(net, sides)
        if mode == "strong":
            loss = loss + (T_SCALE * strong(net, colloc)).square().mean()
        elif mode == "extra_values":
            # Same extra coordinates, output values only. No extra FVM targets.
            loss = loss + net(colloc).square().mean()
    loss.backward()
    if opt is not None:
        opt.step()
    return (perf_counter_ns() - start) / 1e6


def write(name, rows):
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--repeat", action="store_true",help="Write a timing replication without replacing the first measurements")
    options = parser.parse_args()
    update = options.update
    prefix = "update" if update else "benchmark"
    if options.repeat:
        prefix += "_repeat"
    paths = runs()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rng = np.random.default_rng(94519)
    with np.load(d.OUT / "reference.npz") as ref:
        data = dict(ref)
    raw, medians = [], []
    for seed in d.SEEDS:
        run = paths["hybrid", seed]
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        assert (cfg["activation"], cfg["updates"], cfg["batch_size"]) == ("tanh", STEPS, 256)
        net = Field("tanh")
        frozen = torch.load(run / f"model_{STEPS}.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(frozen)
        (x, y), _ = tensors(data, cfg, "cpu")
        opts = {k: torch.optim.Adam(net.parameters(), lr=0.) for k in MODES} if update else {}
        g = torch.Generator().manual_seed(871131)
        rows = []
        for i in range(-WARMUP, REPEATS):
            order = rng.permutation(MODES).tolist()
            if update:
                ms = {name: measure(net, name,
                      (x, y, torch.Generator().manual_seed(871131 + i)), opts[name]) for name in order}
            else:
                idx = torch.randint(len(x), (256,), generator=g)
                xyz, sides, ic, target, _ = training_sites(g)
                common = (x[idx], y[idx], xyz, sides, ic, target)
                ms = {name: measure(net, name, common) for name in order}
            if i < 0:
                continue
            rows.append(dict(seed=seed, repeat=i + 1, order=" ".join(order),
                             **{k + "_ms": ms[k] for k in MODES},
                             pde_extra_ms=ms["strong"] - ms["conditions"],
                             ad_extra_ms=ms["strong"] - ms["extra_values"],
                             vs_values=ms["strong"] / ms["extra_values"],
                             vs_conditions=ms["strong"] / ms["conditions"],
                             vs_data=ms["strong"] / ms["data"]))
        assert all(torch.equal(frozen[k], v) for k, v in net.state_dict().items())
        raw.extend(rows)
        medians.append(dict(seed=seed, **{k: np.median([r[k] for r in rows]) for k in list(rows[0])[3:]}))
        print(medians[-1], flush=True)
    write(prefix + "_raw", raw)
    write(prefix + "_seed_medians", medians)
    write(prefix + "_summary", [dict(metric=k, mean=np.mean(v), sd=np.std(v, ddof=1))
          for k in list(medians[0])[1:] for v in [[r[k] for r in medians]]])
    (OUT / (prefix + "_metadata.json")).write_text(json.dumps({
        "platform": platform.platform(), "processor": platform.processor(),
        "torch": torch.__version__, "intra_op_threads": torch.get_num_threads(),
        "inter_op_threads": torch.get_num_interop_threads(),
        "checkpoint": "Hybrid 10%, Tanh 2x128, step 30000",
        "seeds": list(d.SEEDS), "warmups_per_seed": WARMUP, "paired_trials_per_seed": REPEATS,
        "order": "Random permutation per trial, paired fixed points across variants.",
        "included": "zero_grad(set_to_none=True), forward, loss, backward"
                    + (", sampling, Adam.step(lr=0)" if update else ""),
        "excluded": ("sampling, Adam, " if not update else "") + "validation, model IO, logging",
        "limitations": "Shared CPU. Other jobs may run concurrently. Timings are hardware-specific.",
        "summary": "Mean and sample SD over three seed medians. Ratios paired within trial before median."
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
