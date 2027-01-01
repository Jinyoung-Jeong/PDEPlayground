"""Shared inputs and CSV convention for the 30k Part C diagnostics.
OpenAI Codex assisted with implementation. All checks are read-only on source runs.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import design as d

OUT = d.OUT / "study30" / "diagnosis"
GROUPS = ("hybrid", "mlp", "conditions", "physics")
STEPS = range(500, 30001, 500)
END = int(d.TRAIN_FRAMES[-1])
MM = 1000 * d.gc.H
DX = 1000 * d.gc.L / d.CFG["n"]


def runs():
    items = json.loads((OUT.parent / "manifest.json").read_text(encoding="utf-8"))
    paths = {(r["group"], r["seed"]): Path(r["path"]) for r in items
             if r["group"] in GROUPS and r["percent"] == (0 if r["group"] == "physics" else 10)}
    assert set(paths) == {(g, s) for g in GROUPS for s in d.SEEDS}
    for (g, s), run in paths.items():
        config(run, g, s)
    return paths


def config(run, group, seed):
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    expected = dict(group=group, seed=seed, labels=0 if group == "physics" else 5600,
                    updates=30000, train_end_s=7, activation="tanh", threads=1, device="cpu",
                    hidden=[128, 128], batch_size=256)
    assert all(cfg[k] == v for k, v in expected.items()), run
    return cfg


def save(name, rows, keys):
    """Each row is a seed estimate. Aggregate by equal-weight seeds, never pixels."""
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    assert not df.duplicated(keys + ["seed"]).any()
    grouped = df.groupby(keys, sort=False)
    assert grouped.size().eq(len(d.SEEDS)).all(), name
    metrics = df.columns.difference(keys + ["seed"], sort=False)
    result = grouped[metrics].agg(["mean", "std", "count"])
    result.columns = [f"{k}_{m}" for k, m in result.columns]
    df.to_csv(OUT / (name + ".csv"), index=False, float_format="%.10g")
    result.reset_index().to_csv(OUT / (name + "_summary.csv"), index=False, float_format="%.10g")
    return df
