"""Read-only verification of paired 30k Part A runs. No training or film loading.

    python hw2/verify_part_a.py
    python hw2/verify_part_a.py --seeds 17
    python hw2/verify_part_a.py --tanh-data
"""
# AI use: OpenAI Codex helped implement these independent checks.
import argparse
import csv
import json
from pathlib import Path

import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "hw2_005"
SEEDS = (17, 29, 43)
STEPS = (0, 5000, 15000, 30000)
TIMES = np.arange(201) / 20
N = 96


def split(data, seed, percent=100):
    """Check disjoint cell IDs at every time and reconstruct the actual input arrays."""
    h = data["frames"]
    assert h.shape == (201, N, N) and np.isfinite(h).all()
    np.testing.assert_array_equal(data["times_s"], TIMES)
    np.testing.assert_array_equal(data["t"], np.arange(201) / 200)
    np.testing.assert_array_equal(data["axis"], (np.arange(N) + .5) / N)
    np.testing.assert_array_equal(data["train_frames"], np.arange(1, 141))
    np.testing.assert_array_equal(data["future_frames"], np.arange(141, 201))
    np.testing.assert_array_equal(data["seeds"], SEEDS)
    cells = data["train_order"][SEEDS.index(seed), :, :400]
    val, test = data["val_idx"], data["interp_idx"]
    assert cells.shape == (140, 400) and val.shape == test.shape == (140, 1000)
    ids = np.sort(np.column_stack((cells, val, test)).astype(np.int64), axis=1)
    assert ids.min() >= 0 and ids.max() < N*N and (np.diff(ids, axis=1) > 0).all()

    def select(flat):
        k = np.repeat(np.arange(1, 141), flat.shape[1])
        y, x = np.divmod(flat.ravel(), N)
        xyz = np.column_stack(((x + .5) / N, (y + .5) / N, k / 200))
        return torch.tensor(xyz, dtype=torch.float32), h[k, y, x]

    assert percent in (10, 100)
    return select(cells[:, :4*percent]), select(val)


def weights(path, step):
    state = torch.load(path / f"model_{step:04d}.pt", map_location="cpu", weights_only=True)
    torch.testing.assert_close(state["scale"], torch.tensor([2., 2., 2./.7]))
    assert all(torch.isfinite(x).all() for x in state.values())
    return state


@torch.inference_mode()
def forward(state, activation, xyz):
    # Explicitly reproduce the two hidden layers without calling training code.
    nonlinear = {"tanh": torch.tanh, "silu": torch.nn.functional.silu}[activation]
    out = []
    for batch in xyz.split(8192):
        z = batch * state["scale"] - 1
        for layer in ("net.0", "net.2", "net.4"):
            z = torch.nn.functional.linear(z, state[layer+".weight"], state[layer+".bias"])
            if layer != "net.4":
                z = nonlinear(z)
        out.append(z[:, 0].numpy())
    return np.concatenate(out).astype(np.float64)


def errors(pred, ref):
    mse = np.mean((pred - ref)**2)
    return mse, np.sqrt(mse / np.mean(ref**2))


def check_final(path, state, activation, data, seed, percent):
    with np.load(path / "prediction.npz") as output:
        np.testing.assert_array_equal(output["times_s"], TIMES)
        p = output["frames"].astype(np.float64)
    h = data["frames"]
    assert p.shape == h.shape and np.isfinite(p).all()
    # Verify all saved grid values, including the IC and 60 future frames.
    y, x = np.indices((N, N)).reshape(2, -1)
    xy = (np.column_stack((x, y)) + .5) / N
    for k, plane in enumerate(p):
        xyz = np.column_stack((xy, np.full(N*N, k/200)))
        actual = forward(state, activation, torch.tensor(xyz, dtype=torch.float32))
        np.testing.assert_allclose(actual, plane.ravel(), rtol=1e-5, atol=4e-6,
                                   err_msg=f"{path.name}: saved frame {k}")
    result = json.loads((path / "result.json").read_text(encoding="utf-8"))
    # Index the actual saved grid rather than reusing the input tensors.
    frames = np.arange(1, 141)[:, None]
    training = data["train_order"][SEEDS.index(seed), :, :4*percent]
    for cells, mse, rel in ((training, "train_mse", "train_rel_l2"),
                            (data["val_idx"], "val_mse", "val")):
        idx = frames, *np.divmod(cells, N)
        np.testing.assert_allclose(errors(p[idx], h[idx]), (result[mse], result[rel]),
                                   rtol=5e-5, atol=1e-9, err_msg=f"{path}: saved {rel}")
    for key, idx in (("interp", (frames, *np.divmod(data["interp_idx"], N))),
                     ("future", slice(141, None)), ("final_l2", -1)):
        np.testing.assert_allclose(result[key], errors(p[idx], h[idx])[1], rtol=1e-6, atol=1e-8)


def check_run(path, seed, activation, data, samples, percent=100):
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    expected = dict(group="mlp", percent=percent, observed_frames=140, labels=560*percent,
                    updates=30000, seed=seed, activation=activation, hidden=[128, 128],
                    residual="none", ic_bc=0, train_end_s=7)
    for key, value in expected.items():
        assert config[key] == value, f"{path}: unexpected {key}={config[key]}"
    assert all((path / f"model_{k:04d}.pt").is_file() for k in range(0, 30001, 500))
    with (path / "history.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    np.testing.assert_array_equal([int(r["step"]) for r in rows], np.arange(0, 30001, 100))
    log = {k: np.array([float(row[k]) for row in rows])
           for k in ("train_mse", "train_rel_l2", "val_mse", "val", "lr")}
    assert all(np.isfinite(v).all() and (v >= 0).all() for v in log.values())
    phase = np.maximum(np.arange(0, 30001, 100) - 1, 0) / 29999
    np.testing.assert_allclose(log["lr"], .00055 + .00045 * np.cos(np.pi*phase), rtol=1e-10)
    result = json.loads((path / "result.json").read_text(encoding="utf-8"))
    for key in ("train_rel_l2", "val", "train_mse", "val_mse"):
        assert result[key] == log[key][-1], (path, key)
    for row in rows[1:]:
        assert not any(row[k] for k in ("ic", "bc", "pde"))
        assert np.isfinite(float(row["loss"])) and float(row["loss"]) == float(row["data"])
    for (x, y), mse, rel in zip(samples, ("train_mse", "val_mse"), ("train_rel_l2", "val")):
        # Check all 301 logged ratios against their fixed reference energy.
        np.testing.assert_allclose(np.sqrt(log[mse] / np.mean(y**2)), log[rel], rtol=5e-5)
    # The minibatch loss is recorded before each update. Full training and
    # validation curves correspond to the saved post-update states.
    for step in STEPS:
        state = weights(path, step)
        for (x, y), mse, rel in zip(samples, ("train_mse", "val_mse"), ("train_rel_l2", "val")):
            pred = forward(state, activation, x)
            np.testing.assert_allclose(errors(pred, y), (log[mse][step//100], log[rel][step//100]),
                                       rtol=5e-5, atol=1e-9, err_msg=f"{path} {step} {mse}")
    check_final(path, state, activation, data, seed, percent)
    print(f"PASS {activation} {percent}%, seed {seed}: 301 logs, steps {STEPS}, 201 final frames. "
          f"Train {log['train_rel_l2'][-1]:.4%}, validation {log['val'][-1]:.4%}, "
          f"interpolation {result['interp']:.4%}, future {result['future']:.4%}", flush=True)
    return log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--tanh-data", action="store_true",
                        help="Pair Tanh 100%% and 10%% instead of comparing Tanh and SiLU at 100%%.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(ROOT / "reference.npz") as src:
        data = dict(src)
    pair = [("tanh", 100), ("tanh", 10) if args.tanh_data else ("silu", 100)]
    for seed in args.seeds:
        samples = [split(data, seed, pct) for _, pct in pair]
        paths = [ROOT / "part_a_30k" / a / "runs" / f"mlp_p{pct}_t140_s{seed}" for a, pct in pair]
        torch.testing.assert_close(weights(paths[0], 0), weights(paths[1], 0), rtol=0, atol=0)
        for first, second in zip(samples[0][1], samples[1][1]):
            np.testing.assert_array_equal(first, second)
        if args.tanh_data:
            for full, small in zip(samples[0][0], samples[1][0]):
                # Exactly 40 of the same 400 cells at each time, for both
                # coordinates and labels. A global prefix would change time coverage.
                np.testing.assert_array_equal(full.reshape(140, 400, -1)[:, :40],
                                              small.reshape(140, 40, -1))
        left, right = [check_run(path, seed, a, data, sample, pct)
                       for (a, pct), path, sample in zip(pair, paths, samples)]
        np.testing.assert_array_equal(left["lr"], right["lr"])
        if args.tanh_data:
            for key in ("val", "val_mse"):
                np.testing.assert_allclose(left[key][0], right[key][0], rtol=1e-7)
            print(f"PASS seed {seed}: 5,600 nested labels and identical 140,000 validation points")
        print(f"PASS seed {seed}: disjoint samples, identical initial weights and LR schedule")


if __name__ == "__main__":
    main()
