"""Post-fit diagnostics on the frozen 30,000-update Part A Tanh checkpoints.

No optimizer or model selection. All times, masks and labels come from the
original reference; evaluation uses weights, not downsampled viewer films.
"""
# AI use: OpenAI Codex assisted with implementation and verification.
import argparse
import csv
import json

import numpy as np
import torch

if __package__:
    from . import design as d, train
else:
    import design as d
    import train

ROOT = d.OUT / "part_a_30k" / "tanh"
OUT = ROOT / "data_comparison"


def tests(data):
    k = d.TRAIN_FRAMES[:, None]
    y, x = np.divmod(data["interp_idx"], d.CFG["n"])
    grid = train.grid(data, torch.device("cpu"))
    h = data["frames"]
    return [(grid[k,y,x].reshape(-1,3), torch.from_numpy(h[k,y,x].ravel())),
            (grid[141:].reshape(-1,3), torch.from_numpy(h[141:].ravel()))]


@torch.inference_mode()
def score(folder, seed, pct, samples):
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    expected = dict(activation="tanh", seed=seed, percent=pct, updates=30000, group="mlp",
                    labels=560*pct, observed_frames=140, ic_bc=0, residual="none")
    assert all(result[k] == v for k,v in expected.items())
    net = train.Field(activation="tanh").eval()
    rows = []
    for step in range(0,30001,500):
        net.load_state_dict(torch.load(folder / f"model_{step:04d}.pt", map_location="cpu", weights_only=True))
        row = dict(percent=pct, seed=seed, step=step)
        for metric, (xyz, ref) in zip(("interp", "future"), samples):
            pred = train.predict(net, xyz).double()
            value = (((pred-ref)**2).sum() / ref.square().sum()).sqrt().item()
            if step == 30000:
                # Minor FP32 differences can result from different query batching.
                np.testing.assert_allclose(value, result[metric], rtol=1e-5, atol=1e-7)
                value = result[metric]
            row[metric + "_pct"] = value*100
        rows.append(row)
    path = OUT / f"checkpoints_p{pct}_s{seed}.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(f"PASS {pct}% seed {seed}, {len(rows)} checkpoints, final {rows[-1]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", choices=d.SEEDS, default=d.SEEDS)
    parser.add_argument("--percent", type=int, nargs="+", choices=(10,100), default=[100,10])
    options = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(d.OUT / "reference.npz") as z:
        samples = tests(z)
    assert [len(ref) for _,ref in samples] == [140000,552960]
    for pct in options.percent:
        for seed in options.seeds:
            score(ROOT / "runs" / f"mlp_p{pct}_t140_s{seed}", seed, pct, samples)


if __name__ == "__main__":
    main()
