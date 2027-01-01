"""Prepare the HW2 reference, nested observation sets and paired run list.

Run with Python 3.9+ and NumPy. No optimization or model selection occurs.
All cell indices in the NPZ are local flat indices in [0, n*n), x fastest.
The first 400 entries per train_order row cover all main runs. The longer
prefixes are needed only to concentrate the 3% budget into fewer snapshots.
"""
# AI use: OpenAI Codex assisted with this experiment design and its checks.
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "physics"))
import gravity_current as gc


OUT = ROOT / "artifacts" / "hw2_005"
DEFAULT_ACTIVATION = "tanh"
ACTIVATIONS = ("silu", "tanh")


def output_dir(activation=DEFAULT_ACTIVATION):
    """Both networks share the reference and split. Never reuse another fit."""
    if activation not in ACTIVATIONS:
        raise ValueError(f"Unknown activation {activation!r}")
    return OUT if activation == "tanh" else OUT / activation


CFG = dict(n=96, angle=24, nu=2000, radius=0.135, shape="cap")
FRAME_RATE = 20
LAST_FRAME = int(gc.T * FRAME_RATE)
TRAIN_FRAMES = np.arange(1, 7 * FRAME_RATE + 1)   # k=0 is reserved for the analytic IC
FUTURE_FRAMES = np.arange(TRAIN_FRAMES[-1] + 1, LAST_FRAME + 1)
VIEWER_FRAMES = np.arange(0, LAST_FRAME + 1, FRAME_RATE // 4)
SEEDS = (17, 29, 43)
FRACTIONS = (1, 3, 10, 30, 100)
OBS_PER_FRAME = 400
HOLDOUT = 1000
WET = 0.08e-3 / gc.H
SHOTS = {1: (140,), 3: (5, 70, 140), 5: (5, 35, 70, 105, 140),
         28: tuple(TRAIN_FRAMES[4::5]), 140: tuple(TRAIN_FRAMES)}
SHOT_BUDGET = len(TRAIN_FRAMES) * (OBS_PER_FRAME * 3 // 100)
QUERY_FRAMES = np.setdiff1d(SHOTS[28], SHOTS[5])


def observation_ids(order, percent, shots=140):
    """Return rows (frame, y, x). Few-shot redistributes a fixed 3% budget."""
    if percent not in FRACTIONS or shots not in SHOTS or (shots != len(TRAIN_FRAMES) and percent != 3):
        raise ValueError("Only 3% has the extra 1, 3, 5 and 28 time experiments")
    frames = np.asarray(SHOTS[shots])
    total = len(TRAIN_FRAMES) * OBS_PER_FRAME * percent // 100
    assert total % shots == 0 and total // shots <= order.shape[1]
    cells = order[frames - 1, :total // shots].ravel()
    y, x = np.divmod(cells, CFG["n"])
    return np.column_stack((np.repeat(frames, total // shots), y, x))


def make_splits():
    """Draw by coordinates only. Fixed tests, independent nested draws by seed."""
    rng = np.random.default_rng(2027)
    cells = CFG["n"] ** 2
    ordered = np.array([rng.permutation(cells) for _ in TRAIN_FRAMES])
    val, test, pool = np.split(ordered, [HOLDOUT, 2 * HOLDOUT], axis=1)
    orders = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        orders.append([rng.permutation(row)[:SHOT_BUDGET] for row in pool])
    orders = np.asarray(orders, dtype=np.int32)
    for order in orders:
        for row in np.column_stack((val, test, order)):
            assert len(np.unique(row)) == 2 * HOLDOUT + SHOT_BUDGET
            assert row.min() >= 0 and row.max() < cells
        for shots in SHOTS:
            ids = observation_ids(order, 3, shots)
            assert len(np.unique(ids, axis=0)) == SHOT_BUDGET
            assert len(np.unique(ids[:, 0])) == shots and ids[:, 0].max() == TRAIN_FRAMES[-1]
            if shots < 28:
                assert not np.intersect1d(ids[:, 0], QUERY_FRAMES).size
    assert np.array_equal(np.r_[0, TRAIN_FRAMES, FUTURE_FRAMES], np.arange(LAST_FRAME + 1))
    return val.astype(np.int32), test.astype(np.int32), orders


def matched_windows(prediction, data):
    """Score equal windows at identical held-out locations, three seconds apart."""
    cells = data["interp_idx"][-60:]
    scores = {}
    for start, label in [(80, "late"), (140, "future")]:
        t = np.arange(start + 1, start + 61)[:, None]
        key = (t, *np.divmod(cells, CFG["n"]))
        p, h = prediction[key], data["frames"][key]
        scores[f"matched_{label}"] = float(np.sqrt(np.sum((p-h)**2) / np.sum(h**2)))
    return scores


def score_after_fit(prediction, data):
    """Score a frozen prediction against the saved FVM, never against A/B in the UI."""
    ref = data["frames"]
    pred = np.asarray(prediction, dtype=np.float64)
    if pred.shape == (len(ref), ref.shape[1] ** 2):
        pred = pred.reshape(ref.shape)
    if pred.shape != ref.shape or not np.isfinite(pred).all():
        raise ValueError(f"Expected {len(ref)} finite, signed predictions on the HW1 mesh")

    def relative(p, h):
        return float(np.sqrt(np.sum((p - h)**2) / np.sum(h**2)))

    times, test = data["train_frames"], data["interp_idx"]
    future = data["future_frames"]
    query = np.isin(times, data["query_frames"])
    def observations(field):
        return np.take_along_axis(field[times].reshape(len(times), -1), test, axis=1)
    p, h = observations(pred), observations(ref)
    return dict(interp=relative(p, h), future=relative(pred[future], ref[future]),
                query=relative(p[query], h[query]))


def solve_reference():
    """Run HW1's exact spatial update for 100 blocks of 0.10 s each.

    HW1 hard-codes 40 output intervals over one scaled time unit. For a short
    block, set local time u = blocks * (t - t_start). This divides A and B by
    blocks because both are proportional to 1/nu. Only the internal clock
    changes. The returned coefficients and observations use physical CFG.
    """
    blocks = LAST_FRAME // 2
    a, b = gc.coefficients(CFG["angle"], CFG["nu"])
    n = CFG["n"]
    h = gc.initial(n, CFG["radius"], CFG["shape"])
    frames = np.empty((LAST_FRAME + 1, n, n), dtype=np.float64)
    frames[0] = h
    steps = 0
    for k in range(blocks):
        part = gc.solve(n=n, angle=CFG["angle"], nu=blocks * CFG["nu"],
                        shape="custom", custom=h)
        if k == 0:
            np.testing.assert_allclose(np.array([part["A"], part["B"]]) * blocks, [a, b])
        frames[2*k+1:2*k+3] = part["frames"][[20, 40]]
        h = frames[2*k+2]
        steps += part["steps"]
    drift = np.max(np.abs(frames.mean(axis=(1, 2)) / frames[0].mean() - 1))
    return dict(frames=frames, A=a, B=b, steps=steps, drift=drift)


def generate():
    val, test, orders = make_splits()
    run = solve_reference()
    frames = run["frames"]
    n = CFG["n"]
    assert frames.shape == (LAST_FRAME + 1, n, n) and np.isfinite(frames).all()
    assert run["drift"] < 1e-11 and frames.min() >= 0
    axis = (np.arange(n) + 0.5) / n
    times = np.arange(len(frames))
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(OUT / "reference.npz", **CFG, frames=frames, axis=axis,
                        times_s=times / FRAME_RATE, t=times / LAST_FRAME, A=run["A"], B=run["B"],
                        frame_rate=FRAME_RATE, viewer_frames=VIEWER_FRAMES,
                        obs_per_frame=OBS_PER_FRAME, steps=run["steps"], drift=run["drift"],
                        L=gc.L, H=gc.H, T=gc.T, ic_frame=0,
                        train_frames=TRAIN_FRAMES, future_frames=FUTURE_FRAMES,
                        query_frames=QUERY_FRAMES,
                        val_idx=val, interp_idx=test, seeds=SEEDS, train_order=orders,
                        percentages=FRACTIONS, threshold=WET)
    early = frames[TRAIN_FRAMES].reshape(len(TRAIN_FRAMES), -1)
    print(f"FVM {frames.shape}, {run['steps']} internal steps, max drift {run['drift']:.3g}")
    print(f"A={run['A']:.9f}, B={run['B']:.9f}, train-window wet fraction={np.mean(early >= WET):.4%}")
    with (OUT / "coverage.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "percent", "points", "wet_points", "frames_without_wet_points"])
        for pct in FRACTIONS:
            count = OBS_PER_FRAME * pct // 100
            counts = []
            for seed, order in zip(SEEDS, orders):
                selected = np.take_along_axis(early, order[:, :count], axis=1)
                wet = selected >= WET
                writer.writerow([seed, pct, wet.size, wet.sum(), (~wet.any(axis=1)).sum()])
                counts.append(int(wet.sum()))
            print(f"{pct:3d}%: {count * len(early):5d} observations, wet counts {counts}")

    # Separate observation count from the number of IC and BC constraints.
    with (OUT / "runs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "group", "percent", "labels", "observed_frames",
                         "ic_bc", "residual", "updates", "stage"])
        for seed in SEEDS:
            for pct in FRACTIONS:
                labels = len(TRAIN_FRAMES) * OBS_PER_FRAME * pct // 100
                writer.writerow([seed, "mlp", pct, labels, len(TRAIN_FRAMES), 0, "none", 5000, "main"])
                writer.writerow([seed, "hybrid", pct, labels, len(TRAIN_FRAMES), 1, "strong", 5000, "main"])
            writer.writerow([seed, "conditions", 10, 5600, len(TRAIN_FRAMES), 1, "none", 5000, "main"])
            writer.writerow([seed, "physics", 0, 0, 0, 1, "strong", 5000, "main"])
            for shots in (1, 3, 5, 28):
                writer.writerow([seed, "mlp", 3, SHOT_BUDGET, shots, 0, "none", 5000, "few"])
                writer.writerow([seed, "hybrid", 3, SHOT_BUDGET, shots, 1, "strong", 5000, "few"])
    print(f"36 main + 24 few-shot planned fits before Part C. Wrote inputs to {OUT}")


if __name__ == "__main__":
    generate()
