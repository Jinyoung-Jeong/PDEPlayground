"""Check the HW2 comparisons, individual loss terms and matched ablations.

First run both baseline sweeps. For each activation run train.py --groups hybrid
--percent 10 --omit ic and --omit bc separately. No training occurs here.
"""
# AI use: OpenAI Codex assisted with the audit and implementation.
import csv
import json

import numpy as np
import torch

if __package__:
    from . import design as d, train, verify
    from .check_constraints import measure
else:
    import design as d
    import train
    import verify
    from check_constraints import measure

OUT = d.OUT / "loss_audit"
CASES = {
    "data_100": ("mlp", 100, None),
    "data_10": ("mlp", 10, None),
    "physics": ("physics", 0, None),
    "hybrid_10": ("hybrid", 10, None),
    "without_pde": ("conditions", 10, None),
    "without_ic": ("hybrid", 10, "ic"),
    "without_bc": ("hybrid", 10, "bc"),
}
TERMS = ("data", "ic", "bc", "pde")


def save(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def check_losses(path, active):
    with (path / "history.csv").open(encoding="utf-8", newline="") as f:
        logs = list(csv.DictReader(f))
    assert len(logs) == 50
    ratios = []
    for row in logs:
        assert {k for k in TERMS if row[k]} == active
        np.testing.assert_allclose(sum(float(row[k]) for k in active), float(row["loss"]), rtol=1e-6)
        if int(row["step"]) % 500 == 0:
            assert {k for k in TERMS if row["grad_"+k]} == active
            assert all(float(row["grad_"+k]) > 0 for k in active)
            if {"pde","data"} <= active:
                ratios.append(float(row["grad_pde"]) / float(row["grad_data"]))
    return dict(grad_pde_over_data_median=np.median(ratios) if ratios else None,
                **{"late_loss_"+k:np.mean([float(r[k]) for r in logs[-10:]]) if k in active else None
                   for k in TERMS})


def groups(activation, seed, data, sides, points):
    reference = data["frames"]
    baseline = None
    for name, (group, percent, omit) in CASES.items():
        folder = (OUT / activation / ("without_"+omit)) if omit else d.output_dir(activation) / "runs"
        path = folder / f"{group}_p{percent}_t{140 if percent else 0}_s{seed}"
        c = json.loads((path / "config.json").read_text(encoding="utf-8"))
        r = json.loads((path / "result.json").read_text(encoding="utf-8"))
        assert c["activation"] == r.get("activation", "tanh") == activation
        assert c.get("omit") == r.get("omit") == omit
        assert c["seed"] == seed and c["percent"] == percent and c["group"] == group
        assert c["labels"] == percent*560 and c["updates"] == 5000
        common = {k:c[k] for k in ("seed","optimizer","scheduler","updates","batch_size","start_lr",
                                     "end_lr","hidden","train_end_s","device","activation","threads")}
        if baseline is None:
            baseline = common
        assert common == baseline
        expected = set(TERMS)
        if group == "physics":
            expected.remove("data")
        elif group == "mlp":
            expected = {"data"}
        elif name.startswith("without_"):
            expected.remove(name[8:])
        loss = check_losses(path, expected)
        with np.load(path / "prediction.npz") as z:
            p = z["frames"].astype(float)
        verify.check_scores(path, p, data, r)
        model = train.Field(activation)
        model.load_state_dict(torch.load(path / "model_5000.pt", map_location="cpu", weights_only=True))
        model.eval().requires_grad_(False)
        # Same unseen draws and boundary evaluation as check_constraints.py.
        constraints = measure(model, sides, points)
        # A comparator requiring no new observations: freeze each model's own 7 s estimate.
        frozen = verify.relative(p[140], reference[141:])
        yield dict(activation=activation, seed=seed, case=name,
                   terms="+".join(k for k in TERMS if k in expected),
                   interp=r["interp"], future=r["future"], freeze_own_7s=frozen,
                   final_l2=r["final_l2"], val=r["val"], ic_rel=verify.relative(p[0], reference[0]),
                   **constraints, max_volume_error=r["max_volume_error"],
                   negative_mass=r["negative_mass"], **loss)


def main():
    torch.set_num_threads(1)
    with np.load(d.OUT / "reference.npz") as z:
        data = dict(z)
    verify.check_split(data)
    t, u = np.meshgrid(data["t"][1:141], data["axis"], indexing="ij")
    sides = torch.tensor(np.stack((u, t), -1).reshape(-1, 2), dtype=torch.float32)
    points = torch.rand((16384, 3), generator=torch.Generator().manual_seed(95832))
    points[:, 2] *= 0.7
    rows = []
    for activation in d.ACTIVATIONS:
        for seed in d.SEEDS:
            rows.extend(groups(activation, seed, data, sides, points))
    save("per_seed.csv", rows)
    pairs = []
    for a in d.ACTIVATIONS:
        for case in CASES:
            group = [r for r in rows if r["case"] == case and r["activation"] == a]
            print(a, case, *(round(100*np.mean([r[k] for r in group]), 2)
                              for k in ("interp", "future", "freeze_own_7s", "ic_rel", "max_volume_error")),
                  *(round(np.mean([r[k] for r in group]), 4) for k in ("bc_h_mm", "strong_rms")))
            if case not in ("without_pde","without_ic","without_bc","data_10"):
                continue
            for r in group:
                full = next(q for q in rows if q["seed"] == r["seed"] and q["activation"] == a
                            and q["case"] == "hybrid_10")
                pairs.append(dict(activation=a, baseline=case, seed=r["seed"],
                                  **{k+"_pp":100*(full[k]-r[k]) for k in ("interp","future","ic_rel")},
                                  bc_delta_mm=full["bc_h_mm"]-r["bc_h_mm"]))
    save("hybrid_minus_control.csv", pairs)


if __name__ == "__main__":
    main()
