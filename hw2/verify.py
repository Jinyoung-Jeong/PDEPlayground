"""Read-only checks for HW2 splits and finished runs. No training.

    python hw2/verify.py
    python hw2/verify.py --all
    python hw2/verify.py --activation tanh --run artifacts/hw2_005/runs/hybrid_p10_t140_s17

Default runs are the seed-17 100% and 10% plain MLPs. --run is repeatable.
"""
# AI use: OpenAI Codex helped implement independent numerical checks.
import argparse
import csv
import json
from pathlib import Path

import torch
import numpy as np

if __package__:
    from . import train, design as d
    from .physics_loss import T_END, training_sites
else:
    import train
    import design as d
    from physics_loss import T_END, training_sites

N = 96
CELLS = N * N
EARLY = np.arange(1, 141)
QUERY = np.setdiff1d(np.arange(5, 141, 5), (5, 35, 70, 105, 140))
SHOTS = {1: [140], 3: [5, 70, 140], 5: [5, 35, 70, 105, 140],
         28: list(range(5, 141, 5)), 140: list(EARLY)}
SEEDS = [17, 29, 43]
AXIS = (np.arange(N) + 0.5) / N
TIMES = np.arange(201) / 20


def check_split(data):
    ref = data["frames"]
    assert ref.shape == (201, N, N) and np.isfinite(ref).all() and ref.min() >= 0
    np.testing.assert_allclose(ref.mean((1, 2)), ref[0].mean(), rtol=1e-11)
    for name, value in dict(axis=AXIS, t=np.arange(201) / 200, times_s=TIMES,
                            train_frames=EARLY, future_frames=np.arange(141, 201),
                            query_frames=QUERY, viewer_frames=np.arange(0, 201, 5),
                            seeds=SEEDS).items():
        np.testing.assert_array_equal(data[name], value)
    val, interp = data["val_idx"], data["interp_idx"]
    assert val.shape == interp.shape == (140, 1000)
    assert data["train_order"].shape == (3, 140, 1680)
    for order in data["train_order"]:
        combined = np.column_stack((val, interp, order))
        assert combined.min() >= 0 and combined.max() < CELLS
        assert (np.diff(np.sort(combined, axis=1).astype(np.int64), axis=1) > 0).all()

    def check_tensors(batch, frames, flat):
        k = np.repeat(frames, flat.shape[1])
        y, x = np.divmod(flat.ravel(), N)
        xyz = np.column_stack((AXIS[x], AXIS[y], k / 200))
        np.testing.assert_array_equal(batch[0].numpy(), xyz.astype(np.float32))
        np.testing.assert_array_equal(batch[1].numpy(), ref[k, y, x, None].astype(np.float32))

    plan = train.plan()
    assert len({train.tag(r) for r in plan}) == len(plan)
    assert sum(r["stage"] == "main" for r in plan) == 36
    assert sum(r["stage"] == "few" for r in plan) == 24
    for row in plan:
        batch, validation = train.tensors(data, row, "cpu")
        check_tensors(validation, EARLY, val)
        if row["group"] == "physics":
            assert batch is None and row["labels"] == row["observed_frames"] == row["percent"] == 0
            continue
        count, shots = row["labels"], row["observed_frames"]
        assert count == 560 * row["percent"] and count % shots == 0
        if shots < 140:
            assert count == 1680 and row["stage"] == "few"
        frames = np.array(SHOTS[shots])
        if shots < 28:
            assert not np.intersect1d(frames, QUERY).size
        order = data["train_order"][SEEDS.index(row["seed"])]
        check_tensors(batch, frames, order[frames - 1, :count // shots])
    assert T_END == 0.7
    for seed in SEEDS:
        xyz, sides, ic, _, centers = training_sites(torch.Generator().manual_seed(20000 + seed))
        assert (xyz[:, 2] > 0).all() and xyz[:, 2].max() <= 0.7
        assert sides[:, 1].max() <= 0.7 and not ic[:, 2].any()
        assert centers.min() >= 0 and centers.max() <= 1
    print(f"PASS observation tensors, validation, test isolation and counts for {len(plan)} planned runs")


def relative(p, h):
    return np.sqrt(np.sum((p-h)**2) / np.sum(h**2))


def front_mm(field):
    out = []
    for frame in field:
        wet = np.flatnonzero(frame.max(axis=0) >= .02)
        valid = len(wet) and wet[0] != 0 and wet[-1] != N-1
        out.append((wet[-1]+1) * 200 / N if valid else np.nan)
    return np.array(out)


def check_scores(path, pred, data, result):
    ref = data["frames"]
    for key, frames, idx in (("val", EARLY, "val_idx"), ("interp", EARLY, "interp_idx"),
                             ("query", QUERY, "interp_idx")):
        y, x = np.divmod(data[idx][frames - 1], N)
        coords = frames[:, None], y, x
        score = relative(pred[coords], ref[coords])
        # During training validation is reduced by torch in FP32.
        np.testing.assert_allclose(score, result[key], rtol=3e-5 if key == "val" else 1e-12)
    np.testing.assert_allclose(relative(pred[141:], ref[141:]), result["future"], rtol=1e-12)
    per_time = np.array([relative(p, h) for p, h in zip(pred, ref)])
    volume = abs(pred.sum((1, 2)) / ref[0].sum() - 1)
    target, tip = front_mm(ref), front_mm(pred)
    valid = np.isfinite(tip)
    neg = (pred < 0).mean((1, 2))
    mass = np.maximum(0, -pred).sum((1, 2)) / ref[0].sum()
    actual = np.loadtxt(path / "diagnostics.csv", delimiter=",", skiprows=1)
    expected = np.column_stack((TIMES, per_time, volume, target, tip, neg, mass))
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13, equal_nan=True)
    values = dict(final_l2=per_time[-1], max_volume_error=volume.max(),
                  negative_fraction=neg.mean(), negative_mass=mass.mean(),
                  tip_valid_fraction=valid.mean())
    if valid.any():
        values["tip_mae_mm"] = abs(tip[valid] - target[valid]).mean()
    else:
        assert result["tip_mae_mm"] is None
    for name, value in values.items():
        np.testing.assert_allclose(result[name], value, rtol=1e-11, atol=1e-13)


@torch.no_grad()
def check_checkpoint(path, step, cfg, pred):
    film_path = path / f"step_{step:04}.json"
    assert film_path.stat().st_size <= 32_000_000
    film = json.loads(film_path.read_text(encoding="utf-8"))
    assert film["format"] == "pde-playground/film-v1" and film["step"] == step
    assert film["cfg"] == dict(n=N, angle=24, nu=2000, radius=.135, shape="cap", custom=None)
    assert film["units"] == dict(length_m=.2, height_m=.004, time_s=10)
    assert film["training_end_s"] == 7 and film["times_s"] == list(TIMES[::5])
    suffix = " without " + cfg["omit"].upper() if cfg.get("omit") else ""
    assert film.get("omit") == cfg.get("omit")
    assert film["solver"] == train.NAMES[cfg["group"]] + suffix
    assert film["seed"] == cfg["seed"] and film["labels"] == cfg["labels"]
    # The original tanh films predate the activation field.
    assert film.get("activation", "tanh") == cfg["activation"], film_path
    values = np.asarray(film["frames"])
    assert values.shape == (41, CELLS) and np.isfinite(values).all() and np.abs(values).max() < 100
    if step == cfg["updates"]:
        np.testing.assert_allclose(values, pred[::5].reshape(41, CELLS), atol=5.1e-8, rtol=0)

    # Recompute the forward pass directly from the weights, including all
    # viewer times and additional non-viewer times for the final prediction.
    state = torch.load(path / f"model_{step:04}.pt", map_location="cpu", weights_only=True)
    torch.testing.assert_close(state["scale"], torch.tensor([2., 2., 2./.7]))
    count = 201 if step == cfg["updates"] else 41
    rng = np.random.default_rng(step)
    k = np.repeat(np.arange(count), 32)
    y, x = rng.integers(0, N, size=(2, len(k)))
    z = np.column_stack((AXIS[x], AXIS[y], k / (count - 1)))
    z = torch.as_tensor(z, dtype=torch.float32) * state["scale"] - 1
    nonlinear = {"silu": torch.nn.functional.silu, "tanh": torch.tanh}[cfg["activation"]]
    for layer in ("net.0", "net.2", "net.4"):
        z = torch.nn.functional.linear(z, state[layer + ".weight"], state[layer + ".bias"])
        if layer != "net.4":
            z = nonlinear(z)
    saved = pred[k, y, x] if count == 201 else values[k, N*y+x]
    np.testing.assert_allclose(z.numpy()[:, 0], saved, rtol=1e-5, atol=3e-6)


def check_run(path, data, activation):
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    result = json.loads((path / "result.json").read_text(encoding="utf-8"))
    assert cfg["activation"] == activation, f"{path}: expected {activation}, got {cfg['activation']}"
    assert result.get("activation", "tanh") == activation, path
    assert cfg["train_end_s"] == 7 and cfg["hidden"] == [128, 128]
    planned = next(r for r in train.plan() if train.tag(r) == train.tag(cfg))
    assert all(cfg[k] == result[k] == v for k, v in planned.items())
    assert result.get("omit") == cfg.get("omit")
    if cfg.get("omit"):
        assert cfg["omit"] in ("ic", "bc") and cfg["group"] == "hybrid" and cfg["percent"] == 10
        assert path.parent.name == "without_" + cfg["omit"]
    active = set()
    if cfg["labels"]:
        active.add("data")
    if cfg["ic_bc"]:
        active.update(("ic","bc"))
    if cfg["residual"] != "none":
        active.add("pde")
    active.discard(cfg.get("omit"))
    with np.load(path / "prediction.npz") as pred:
        np.testing.assert_array_equal(pred["times_s"], TIMES)
        h = pred["frames"].astype(float)
    assert h.shape == (201, N, N) and np.isfinite(h).all()
    check_scores(path, h, data, result)
    with (path / "history.csv").open(newline="") as f:
        history = list(csv.DictReader(f))
    assert [int(r["step"]) for r in history] == list(range(100, cfg["updates"]+1, 100))
    assert float(history[-1]["val"]) == result["val"]
    for row in history:
        components = ("data", "ic", "bc", "pde")
        assert {k for k in components if row[k]} == active
        terms = [float(row[k]) for k in components if row[k]]
        np.testing.assert_allclose(sum(terms), float(row["loss"]), rtol=1e-6)
        if int(row["step"]) % 500 == 0:
            assert {k for k in components if row["grad_"+k]} == active
            check_checkpoint(path, int(row["step"]), cfg, h)
    print(f"PASS {activation} {path.name}: checkpoints and films, scores, diagnostics. "
          f"interp={result['interp']:.6f} future={result['future']:.6f} "
          f"valid tips={result['tip_valid_fraction']:.1%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activation", choices=d.ACTIVATIONS, default=d.DEFAULT_ACTIVATION)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--run", type=Path, action="append", help="finished run directory")
    select.add_argument("--all", action="store_true", help="all finished runs")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(d.OUT / "reference.npz") as source:
        data = dict(source)
    check_split(data)
    run_dir = d.output_dir(args.activation) / "runs"
    runs = args.run or [run_dir / f"mlp_p{p}_t140_s17" for p in (100, 10)]
    if args.all:
        runs = sorted(f.parent for f in run_dir.glob("*/result.json"))
        if not runs:
            parser.error("No completed runs.")
    for path in runs:
        check_run(path, data, args.activation)


if __name__ == "__main__":
    main()
