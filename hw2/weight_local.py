"""Common four-cell flux-balance test for the 27 fixed-weight fits.

Run python -B hw2/weight_local.py after training. --smoke checks the
existing anchors and one IC/BC control without writing any tables.
OpenAI Codex assisted with implementation and testing.
"""
import argparse
from pathlib import Path
from time import perf_counter

import weight_audit as audit  # Sets CPU thread limits before numerical imports.
import integral_local as local
import numpy as np
import pandas as pd
import torch


GROUPS = ("conditions", "strong_w10", "strong_w25", "strong_w50", "hybrid",
          "box_w10", "box_w25", "box_w50", "box")
KEYS = ["group", "period", "cells", "zone"]


def reuse(item, centers):
    """Bind the old measurements to the same centers and final weights."""
    path = local.DEST / f"local_{item['group']}_{item['seed']}.csv"
    if not path.is_file():
        return None
    raw = pd.read_csv(path)
    raw = raw.loc[raw.cells == 4].reset_index(drop=True)
    model = audit.audit.train.Field("tanh").eval()
    model.load_state_dict(audit.audit.weights(Path(item["path"]), 30000))
    model = model.double().requires_grad_(False)
    xyz = centers[["x", "y", "t"]].values
    field = local.functions(model)
    np.testing.assert_allclose(local.TAU * field(xyz, None), raw.r_center, rtol=1e-11, atol=1e-12)
    # Re-evaluate one box in every time-zone stratum with order-12 face quadrature.
    idx = np.arange(0, len(centers), local.COUNT)
    width = np.array([4/local.N, 4/local.N, .025])
    sample = local.faces(field, xyz[idx], width, 12)
    np.testing.assert_allclose(sample, raw.balance_q12.iloc[idx], rtol=1e-10, atol=1e-12)
    return raw


def measure(item, centers):
    started = perf_counter()
    audit.check_config(item)
    raw = reuse(item, centers) if item["group"] in ("hybrid", "box") else None
    source = "verified cache" if raw is not None else "computed"
    if raw is None:
        # Restrict evaluation only AFTER drawing centers. Changing the largest
        # box before sampling would change the margin, strata and common sites.
        widths = local.WIDTHS
        try:
            local.WIDTHS = (4,)
            raw = local.evaluate(item, centers)
        finally:
            local.WIDTHS = widths
    assert raw.group.eq(item["group"]).all() and raw.seed.eq(item["seed"]).all()
    assert raw.cells.eq(4).all() and len(raw) == len(centers) == 960
    assert np.isfinite(raw.select_dtypes(include=np.number).values).all()
    pd.testing.assert_frame_equal(raw[centers.columns], centers, check_exact=False, rtol=1e-11, atol=1e-13)
    rows = local.aggregate(raw)
    assert len(rows) == 8 and set(rows.period) == {"train", "future"}
    assert set(rows.zone) == {"all", *local.ZONES}
    print(item["group"], item["seed"], source, f"{perf_counter()-started:.2f} s", flush=True)
    return rows


def crosscheck(table, filename, keys):
    """Require identical columns and consistency with the prior anchor study."""
    assert np.isfinite(table.select_dtypes(include=np.number).values).all()
    path = local.DEST / filename
    if path.is_file():
        old = pd.read_csv(path)
        assert list(old) == list(table)
        expected = old[(old.cells == 4) & old.group.isin(("hybrid", "box"))]
        actual = table[table.group.isin(("hybrid", "box"))]
        pd.testing.assert_frame_equal(actual.set_index(keys).sort_index(), expected.set_index(keys).sort_index(),
                                      check_exact=False, check_dtype=False, rtol=1e-8, atol=1e-11)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="read-only test of controls and anchors")
    args = ap.parse_args()
    if not __debug__:
        ap.error("verification requires assertions enabled")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    items = {(r["group"], r["seed"]): r for r in audit.plan()}
    order = [(g, seed) for g in GROUPS for seed in audit.SEEDS]
    assert set(items) == set(order)
    if args.smoke:
        order = [k for k in order if k[0] in ("hybrid", "box") or k == ("conditions", 17)]
    missing = [k for k in order if not (Path(items[k]["path"]) / "result.json").is_file()]
    if missing:
        ap.error(f"{len(missing)} incomplete training runs")
    assert local.WIDTHS == (2, 4, 8) and local.Q == (2, 4, 8, 12)
    centers = local.centers()
    rows = pd.concat([measure(items[k], centers) for k in order], ignore_index=True)
    crosscheck(rows, "local_by_seed.csv", KEYS + ["seed"])
    summary = local.summarize(rows[rows.group.ne("conditions")] if args.smoke else rows, KEYS)
    crosscheck(summary, "local_summary.csv", KEYS)
    if args.smoke:
        print("PASS read-only local-balance checks")
        return
    assert len(rows) == 216 and len(summary) == 72
    for frame, name in ((rows, "local_by_seed.csv"), (summary, "local_summary.csv")):
        frame.to_csv(audit.OUT / name, index=False, float_format="%.12g")
    print("PASS four-cell balance: 27 fits, 960 common boxes per fit, 3-seed mean and sample SD")


if __name__ == "__main__":
    main()
