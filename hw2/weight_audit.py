"""Read-only audit of the fixed PDE-weight study. AI use: OpenAI Codex.

From PDEPlayground, use python -B hw2/weight_audit.py --partial during
training, then --strict. Only weights/audit_*.{json,csv} are written.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import torch

if __package__:
    from . import audit30 as audit, physics_loss as physics
else:
    import audit30 as audit
    import physics_loss as physics


BASE = audit.BASE
OUT = BASE / "weights"
SEEDS = (17, 29, 43)
LEVELS = (.1, .25, .5)
read = audit.read


def plan():
    """Check the physical fits, with a single shared IC/BC control per seed."""
    items = read(OUT / "manifest.json")
    prior = read(BASE / "manifest.json") + read(BASE / "integral" / "manifest.json")
    expected = {"conditions": ("none", 0.), "hybrid": ("strong", 1.), "box": ("box", 1.)}
    for kind in ("strong", "box"):
        for w in LEVELS:
            expected[f"{kind}_w{round(100*w):02}"] = kind, w
    assert len(items) == len(set(Path(r["path"]).resolve() for r in items)) == 27
    assert {(r["group"], r["seed"]) for r in items} == {(g, s) for g in expected for s in SEEDS}
    for r in items:
        g, s, w = r["group"], r["seed"], r["pde_weight"]
        assert expected[g] == (r["residual"], w) and r["percent"] == 10
        if w in LEVELS:
            path = OUT / "runs" / f"{g}_p10_t140_s{s}"
            assert r["source"] == "weights" and path == Path(r["path"]) == Path(r["films"])
            audit.train.NAMES[g] = f"Data + physics ({r['residual']}, PDE weight {w:g})"
        else:
            old, = [x for x in prior if (x["group"], x["seed"], x["percent"]) == (g, s, 10)]
            assert all(r[k] == old[k] for k in ("path", "films", "source"))
    return items


def check_config(r):
    path = Path(r["path"])
    cfg, result = read(path / "config.json"), read(path / "result.json")
    shared = dict(seed=r["seed"], group=r["group"], percent=10, labels=5600, observed_frames=140,
                  ic_bc=1, residual=r["residual"], updates=30000, stage="main", activation="tanh")
    if r["pde_weight"] in LEVELS:
        shared["pde_weight"] = r["pde_weight"]
    else:
        assert "pde_weight" not in result
    assert all(result[k] == v for k, v in shared.items())
    assert "method" not in result and "omit" not in result
    assert cfg == dict(shared, device="cpu", threads=1, train_end_s=7, hidden=[128, 128],
                       optimizer="Adam", scheduler="cosine", start_lr=.001, end_lr=.0001,
                       batch_size=256, torch="2.5.1+cpu", ai_use="OpenAI Codex"), cfg
    assert result["median_ms"] > 0 and math.isfinite(result["median_ms"])
    return cfg, result


def check_log(path, weight, result):
    rows = audit.table(path / "history.csv")
    assert [int(r["step"]) for r in rows] == list(range(100, 30001, 100))
    active = {"data", "ic", "bc"} | ({"pde"} if weight else set())
    assert not any(k.startswith("lambda_") for k in rows[0])
    previous = max_mismatch = 0.
    for r in rows:
        k = int(r["step"])
        lr = .00055 + .00045 * math.cos(math.pi * (k - 1) / 29999)
        assert math.isclose(float(r["lr"]), lr, rel_tol=1e-12)
        assert previous < float(r["elapsed_s"]) < math.inf and 0 <= float(r["val"]) < math.inf
        previous = float(r["elapsed_s"])
        assert {key for key in audit.KEYS if r[key]} == active
        assert all(0 <= float(r[key]) < math.inf for key in active)
        expected = sum(float(r[key]) for key in ("data", "ic", "bc"))
        if weight:
            expected += weight * float(r["pde"])
        observed = float(r["loss"])
        assert math.isclose(observed, expected, rel_tol=3e-7), (path, k, observed, expected)
        max_mismatch = max(max_mismatch, abs(observed - expected))
        grads = {key for key in audit.KEYS if r["grad_" + key]}
        assert grads == (active if k % 500 == 0 else set())
        assert all(0 < float(r["grad_" + key]) < math.inf for key in grads)
    assert all(float(rows[-1][k]) == result[k] for k in ("val", "elapsed_s"))
    return {int(r["step"]): r for r in rows}, max_mismatch


def paired_probes():
    """Test IC/BC pairing and RNG advancement without any optimizer updates."""
    assert physics.BOX == (4/96, 4/96, 1/40)
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = audit.train.Field("tanh").eval()
        streams = {k: torch.Generator().manual_seed(20000 + seed) for k in ("none", "strong", "box")}
        for _ in range(2):
            terms = {k: physics.physics_terms(net, gen, "cpu", torch.float32, k)
                     for k, gen in streams.items()}
            assert set(terms["none"]) == {"ic", "bc"}
            for k in ("strong", "box"):
                assert set(terms[k]) == {"ic", "bc", "pde"}
                assert terms[k]["pde"].isfinite() and terms[k]["pde"] > 0
                assert torch.equal(streams[k].get_state(), streams["none"].get_state())
                for term in ("ic", "bc"):
                    assert torch.equal(terms["none"][term], terms[k][term])


def verify_run(item, data, xyz):
    path, films = Path(item["path"]), Path(item["films"])
    cfg, result = check_config(item)
    logs, discrepancy = check_log(path, item["pde_weight"], result)
    with np.load(path / "prediction.npz") as saved:
        np.testing.assert_array_equal(saved["times_s"], data["times_s"])
        assert saved["frames"].dtype == np.float32
        pred = saved["frames"].astype(np.float64)
    assert pred.shape == (201, 96, 96) and np.isfinite(pred).all()
    # Independent score formulas, all 201 time rows, validation and held-out splits.
    audit.verify.check_scores(path, pred, data, result)
    scores = audit.metrics(data, pred, cfg, result)
    # All checkpoint tensors, file counts, validation replay at 500 and 30k,
    # sample of step-500 film and every pixel in the final film vs. saved prediction.
    init, count, ready = audit.check_files(item, cfg, path, data, pred, logs)
    assert ready and count == 60
    if init != "saved":
        assert item["source"] == "review"
    restored = 0
    if films != path:
        restored = sum(r["origin"] == "restored_posthoc" for r in read(films / "provenance.json"))
    if item["source"] == "weights":
        for step in (500, 15000, 30000):
            film = read(films / f"step_{step:04}.json")
            for key in ("seed", "residual", "pde_weight", "labels", "activation"):
                assert film[key] == cfg[key]
            assert film["step"] == step
    # Replay the full final field using explicit linear and tanh operations.
    replay = audit.infer(audit.weights(path, 30000), xyz).numpy().reshape(pred.shape)
    gap = np.max(np.abs(replay - pred))
    assert gap < 3e-6, (path, gap)
    return dict(init=init, checkpoints=60, films=count, posthoc_films=restored, logs=300,
                gradient_logs=60, objective_max_abs=discrepancy, prediction_max_abs=gap,
                elapsed_s=result["elapsed_s"], median_ms=result["median_ms"], **scores)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--partial", action="store_true", help="skip runs without result.json")
    mode.add_argument("--strict", action="store_true", help="require all 27 complete runs")
    args = ap.parse_args()
    if not __debug__:
        ap.error("verification requires assertions enabled")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    items = plan()
    if args.strict:
        missing = [Path(r["path"]).name for r in items if not (Path(r["path"]) / "result.json").is_file()]
        if missing:
            ap.error(f"still missing {len(missing)} result files: {', '.join(missing)}")
    with np.load(audit.d.OUT / "reference.npz") as z:
        data = dict(z)
    audit.tests.splits(data)
    checks = {**audit.tests.reference(data), **audit.tests.physics(data)}
    paired_probes()
    xyz = audit.train.grid(data, "cpu").reshape(-1, 3)
    print("PASS FVM, disjoint samples, formulas, paired IC/BC and RNG probes", flush=True)
    rows = []
    for item in items:
        row = {k: item[k] for k in ("group", "seed", "residual", "pde_weight", "source")}
        row["status"] = "pending"
        rows.append(row)
        path = Path(item["path"])
        if (path / "result.json").is_file():
            print("Checking", path.name, flush=True)
            row.update(status="pass", **verify_run(item, data, xyz))
    done = [r for r in rows if r["status"] == "pass"]
    assert args.partial or len(done) == len(items)
    checks.update(completed=len(done), planned=len(items), mode="partial" if args.partial else "strict",
                  shared_control="Data + IC + BC, no PDE. One control fit per seed.",
                  relative_l2="FVM denominator, signed prediction, no clipping. CSV metrics in % or mm.",
                  logs="Pre-update batch losses and unweighted gradient norms. Post-update validation.",
                  limitations=[
                      "Logged gradients checked for schedule and validity only. No pre-update states or batch traces.",
                      "Reconstructed initial states checked against paired Part A weights for older review runs.",
                      "Film coverage and checkpoint tensors checked every 500; image contents sampled at 500 and final.",
                      "504 sites vs 21 boxes x 24 face evaluations. Counts of independent residuals differ.",
                      "Wall-clock timings depend on concurrent load."])
    prefix = "audit_partial_" if args.partial else "audit_"
    with (OUT / (prefix + "by_seed.csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for r in rows for key in r)))
        w.writeheader()
        w.writerows(rows)
    (OUT / (prefix + "checks.json")).write_text(json.dumps(checks, indent=2, allow_nan=False), encoding="utf-8")
    print(f"PASS {len(done)}/{len(items)} fits, {len(items)-len(done)} pending ({checks['mode']})")


if __name__ == "__main__":
    main()
