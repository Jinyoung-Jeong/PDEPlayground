"""Fixed-probe gradients at the 60 post-update checkpoints of each PDE weight fit.

AI use: OpenAI Codex assisted with this implementation and its checks.
Run python hw2/weight_grads.py after training. While training, --kind strong
or --kind box with --wait populates only the per-run cache. Then use
python hw2/weight_grads.py --summarize and python hw2/weight_grad_plots.py.
"""
import os
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
from itertools import combinations
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import torch
from c30grad import config, cosine, d, Field, pl, probes, STEPS, tensors, vector

BASE = d.OUT / "study30"
OUT = BASE / "weights"
KEYS = ["residual", "pde_weight", "active"]
WEIGHTS = (0, .1, .25, .5, 1)
KINDS = ("strong", "box")
PHASES = dict(early=(0, 15000), late=(15000, 30000), last5k=(25000, 30000), all=(0, 30000))


def runs():
    spec = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    assert len(spec) == 27
    # Three condition-only runs are shared. Raw PDE probes at zero are hypothetical.
    rows = [dict(row, residual=kind, active=int(row["pde_weight"] > 0))
            for kind in KINDS for row in spec if row["residual"] in ("none", kind)]
    assert len(rows) == 30 and {(r["residual"], r["pde_weight"], r["seed"]) for r in rows} == {
        (k, w, s) for k in KINDS for w in WEIGHTS for s in d.SEEDS}
    for r in rows:
        assert r["percent"] == 10
        assert r["active"] == (r["group"] != "conditions")
    return rows


def cache(r):
    return OUT / f"grad_{r['residual']}_{r['group']}_s{r['seed']}.csv"


def tag(r):
    return {k: r[k] for k in KEYS + ["seed"]}


def gradients(net, obs, sites, boxes, kind, w):
    x, y = obs
    colloc, side, ic, h0 = sites
    loss, g = {}, {}
    for key, fn in [("data", lambda: (net(x) - y).square().mean()),
                    ("ic", lambda: (net(ic) - h0).square().mean()),
                    ("bc", lambda: pl.periodic_loss(net, side))]:
        net.zero_grad(set_to_none=True)
        term = fn()
        term.backward()
        loss[key], g[key] = term.item(), vector(net)
    net.zero_grad(set_to_none=True)
    loss["pde"] = 0.
    # Exact seeds, chunk sizes, scaling and reductions of c30grad/integral_audit.
    points, fn, n = (colloc, pl.strong, 1024) if kind == "strong" else (boxes, pl.box_residual, 42)
    for chunk in points.split(n):
        term = (pl.T_SCALE * fn(net, chunk)).square().sum() / len(points)
        term.backward()
        loss["pde"] += term.item()
    g["pde"] = vector(net)
    net.zero_grad(set_to_none=True)
    norms = {"g_" + k: v.norm().item() for k, v in g.items()}
    angles = {"cos_" + a + "_" + b: cosine(g[a], g[b]) for a, b in combinations(g, 2)}
    data, pde = g["data"], g["pde"]
    cond = g["ic"] + g["bc"]
    phys = cond + w * pde
    total = data + phys

    def project(v):
        return float((v @ data) / (data @ data))

    ratio = norms["g_pde"] / norms["g_data"]
    result = dict(**loss, **norms, **angles,
                  weighted_pde=w*loss["pde"], weighted_g_pde=w*norms["g_pde"],
                  pde_to_data=ratio, weighted_ratio=w*ratio,
                  cond_projection=project(cond), pde_projection=project(w*pde),
                  total_projection=project(total),
                  cos_data_cond=cosine(data, cond), cos_data_physics=cosine(data, phys),
                  cos_data_total=cosine(data, total),
                  cancellation_ratio=float(total.norm()) / (norms["g_data"] + norms["g_ic"]
                                                              + norms["g_bc"] + w*norms["g_pde"]))
    assert np.isfinite(list(result.values())).all()
    return result


def process(r, data, sites, boxes, net):
    run = Path(r["path"])
    cfg = config(run, r["group"], r["seed"])
    kind, w = r["residual"], r["pde_weight"]
    assert cfg["residual"] == (kind if w else "none") and cfg["ic_bc"] == 1
    assert cfg.get("pde_weight", float(w > 0)) == w
    obs, _ = tensors(data, cfg, "cpu")
    assert obs[0].shape == (5600, 3)
    rows = []
    for step in STEPS:
        net.load_state_dict(torch.load(run / f"model_{step:04}.pt", map_location="cpu", weights_only=True))
        rows.append(dict(**tag(r), step=step, **gradients(net, obs, sites, boxes, kind, w)))
    df = pd.DataFrame(rows)
    np.testing.assert_allclose(df.total_projection, 1 + df.pde_projection + df.cond_projection, atol=1e-10)
    np.testing.assert_allclose(df.pde_projection, df.weighted_ratio * df.cos_data_pde, atol=1e-10)
    if w == 1:
        anchor = BASE / ("diagnosis/gradient_fixed.csv" if kind == "strong" else "integral/probe_by_seed.csv")
        prev = pd.read_csv(anchor)
        prev = prev[prev.seed == r["seed"]].sort_values("step")
        cols = prev.columns.intersection(df.columns)
        assert len(cols) >= 12
        np.testing.assert_allclose(df[cols], prev[cols], rtol=2.e-7, atol=2.e-10)
    path = cache(r)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)
    print(f"{path.name} 60 checkpoints passed", flush=True)


def compute(rows, wait, redo):
    with np.load(d.OUT / "reference.npz") as z:
        data = dict(z)
    sites = probes(data)
    boxes = torch.rand(672, 3, generator=torch.Generator().manual_seed(85903))
    net = Field("tanh").eval()
    todo = [r for r in rows if redo or not cache(r).exists()]
    deadline = time.monotonic() + 1800
    while todo:
        ready = [r for r in todo if (Path(r["path"]) / "result.json").is_file()]
        if not ready:
            if not wait or time.monotonic() > deadline:
                raise RuntimeError(f"Still missing {len(todo)} completed runs. First: {todo[0]['path']}")
            time.sleep(5)
            continue
        for r in ready:
            process(r, data, sites, boxes, net)
            todo.remove(r)


def history(row):
    df = pd.read_csv(Path(row["path"]) / "history.csv")
    np.testing.assert_array_equal(df.step, np.arange(100, 30001, 100))
    w = row["pde_weight"]
    keys = ["data", "ic", "bc"] + (["pde"] if w else [])
    assert np.isfinite(df[keys + ["loss", "val", "lr"]]).all().all()
    assert np.isfinite(df.loc[df.step % 500 == 0, ["grad_" + k for k in keys]]).all().all()
    if not w:
        assert df[["pde", "grad_pde"]].isna().all().all()
    df["weighted_pde"] = w * df.pde.fillna(0)
    np.testing.assert_allclose(df.loss, df.data + df.ic + df.bc + df.weighted_pde, rtol=2e-6)
    df["weighted_g_pde"] = w * df.grad_pde if w else np.where(df.step % 500 == 0, 0.0, np.nan)
    df["pde_to_data"] = df.grad_pde / df.grad_data
    df["weighted_ratio"] = df.weighted_g_pde / df.grad_data
    for key, value in tag(row).items():
        df[key] = value
    return df[KEYS + ["seed"] + [k for k in df if k not in KEYS + ["seed"]]]


def save(name, df, extra):
    keys = KEYS + [extra]
    assert not df.duplicated(keys + ["seed"]).any()
    df = df.sort_values(["residual", "pde_weight", "seed", extra])
    df.to_csv(OUT / f"grad_{name}_by_seed.csv", index=False, float_format="%.12g")
    groups = df.groupby(keys)
    assert groups.size().eq(len(d.SEEDS)).all()
    stats = groups[df.columns.difference(keys + ["seed"], sort=False)].agg(["mean", "std"])
    stats.columns = [f"{k}_{'sd' if s == 'std' else s}" for k, s in stats.columns]
    stats = stats.reset_index()
    stats.to_csv(OUT / f"grad_{name}_summary.csv", index=False, float_format="%.12g")
    return stats


def phases(df, logged):
    rows = []
    for key, f in df.groupby(KEYS + ["seed"]):
        m = dict(zip(KEYS + ["seed"], key))
        hist = logged[(logged.seed == m["seed"]) & (logged.residual == m["residual"])
                      & (logged.pde_weight == m["pde_weight"])]
        for phase, (a, b) in PHASES.items():
            t = f[(f.step > a) & (f.step <= b)]
            h = hist[(hist.step > a) & (hist.step <= b) & (hist.step % 500 == 0)]
            assert len(t) == len(h) == (b - a) // 500
            # First reduce across time *within* a seed, then summarize three seeds.
            med = t.drop(columns=KEYS + ["seed", "step", "cos_data_pde", "pde_to_data"]).median().to_dict()
            rows.append(dict(**m, phase=phase, n_steps=len(t), **med,
                             median_cos=t.cos_data_pde.median(), mean_cos=t.cos_data_pde.mean(),
                             median_ratio=t.pde_to_data.median(),
                             n_negative=(t.cos_data_pde < 0).sum(),
                             negative_rate=(t.cos_data_pde < 0).mean(),
                             physics_against_data=(t.cos_data_physics < 0).mean(),
                             total_against_data=(t.cos_data_total < 0).mean(),
                             pde_overrides_data=(t.pde_projection < -1).mean(),
                             pde_flips_total=((1+t.cond_projection > 0) & (t.total_projection < 0)).mean(),
                             pde_rescues_total=((1+t.cond_projection < 0) & (t.total_projection > 0)).mean(),
                             logged_ratio=h.pde_to_data.median() if m["active"] else np.nan,
                             logged_weighted_ratio=h.weighted_ratio.median()))
    return pd.DataFrame(rows)


def summarize(rows):
    fixed = []
    for r in rows:
        frame = pd.read_csv(cache(r))
        np.testing.assert_array_equal(frame.step, list(STEPS))
        for k, value in tag(r).items():
            assert frame[k].eq(value).all(), cache(r)
        fixed.append(frame)
    fixed = pd.concat(fixed, ignore_index=True)
    logged = pd.concat([history(r) for r in rows], ignore_index=True)
    assert np.isfinite(fixed.drop(columns="residual")).all().all()
    # At zero IC + BC is all the physics. Both diagnostics share model and labels.
    zero = fixed[fixed.active == 0].sort_values(["seed", "step"])
    same = ["data", "ic", "bc", "g_data", "g_ic", "g_bc", "cos_data_physics", "cos_data_total",
            "total_projection", "cond_projection", "weighted_ratio", "weighted_pde"]
    np.testing.assert_allclose(zero[zero.residual == "box"][same], zero[zero.residual == "strong"][same])
    np.testing.assert_array_equal(zero[["weighted_pde", "weighted_ratio", "pde_projection"]].to_numpy(), 0)
    save("fixed", fixed, "step")
    save("logged", logged, "step")
    summary = save("phases", phases(fixed, logged), "phase")
    print(summary.loc[summary.phase == "late", KEYS + ["median_cos_mean", "weighted_ratio_mean",
          "negative_rate_mean", "pde_projection_mean", "total_against_data_mean"]].to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=KINDS)
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows = runs()
    if not args.summarize:
        compute([r for r in rows if args.kind in (None, r["residual"])], args.wait, args.redo)
    if not args.kind:
        summarize(rows)


if __name__ == "__main__":
    main()
