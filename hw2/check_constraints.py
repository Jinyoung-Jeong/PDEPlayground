"""Post-fit checks on the paired 10% controls and the physics-only reference."""
# AI use: OpenAI Codex assisted with post-fit diagnostics.
import argparse
import csv
import json
import torch
import numpy as np

if __package__:
    from . import train, design as d
    from .physics_loss import flux, strong
else:
    import train
    import design as d
    from physics_loss import flux, strong


def rms(x):
    return float(x.square().mean().sqrt())


def measure(net, side, interior):
    u, t = side.split(1, 1)
    lo, hi = torch.zeros_like(u), torch.ones_like(u)
    faces = [(lo, u, t), (hi, u, t), (u, lo, t), (u, hi, t)]
    z = torch.cat([torch.cat(row, 1) for row in faces]).requires_grad_(True)
    h, qx, qy = flux(net, z)
    l, r, b, a = h.chunk(4)
    ql, qr, _, _ = qx.chunk(4)
    _, _, qb, qa = qy.chunk(4)
    res = torch.cat([strong(net, p).detach() for p in interior.split(1024)])
    return dict(bc_h_mm=4*rms(torch.cat([l-r, b-a])),
                bc_flux_rms=rms(torch.cat([ql-qr, qb-qa])), strong_rms=rms(res))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activation", choices=d.ACTIVATIONS, default=d.DEFAULT_ACTIVATION)
    args = parser.parse_args()
    output = d.output_dir(args.activation)
    torch.set_num_threads(1)
    with np.load(d.OUT / "reference.npz") as data:
        axis, tau, h = data["axis"], data["t"], data["frames"]
    # Shared, fresh interior points. Paired boundary coordinates at all 96 centers.
    times, space = np.meshgrid(tau[1:], axis, indexing="ij")
    sides = torch.as_tensor(np.stack([space, times], -1), dtype=torch.float32)
    points = torch.rand((16384, 3), generator=torch.Generator().manual_seed(95832))
    rows = []
    def slope(z):
        middle = z[140, 47:49].mean(0)*4.
        return -np.diff(middle).min() / (200/96)
    for spec in train.plan():
        if spec["percent"] not in (0, 10):
            continue
        path = output / "runs" / train.tag(spec)
        if not (path / "result.json").is_file():
            continue
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        result = json.loads((path / "result.json").read_text(encoding="utf-8"))
        if cfg["activation"] != args.activation or result.get("activation", "tanh") != args.activation:
            raise ValueError(f"{path}: expected {args.activation}")
        net = train.Field(activation=args.activation)
        net.load_state_dict(torch.load(path / "model_5000.pt", map_location="cpu", weights_only=True))
        net.eval().requires_grad_(False)
        with np.load(path / "prediction.npz") as z:
            pred = z["frames"].astype(float)
        row = dict(group=spec["group"],seed=spec["seed"],
                   ic_rel_l2=np.sqrt(np.sum((pred[0]-h[0])**2)/np.sum(h[0]**2)),
                   slope7_mm_mm=slope(pred), reference_slope7_mm_mm=slope(h))
        for lo, hi, label in [(0,140,"train"), (140,200,"future")]:
            xyz = points.clone()
            xyz[:,2] = (lo + (hi-lo)*points[:,2])/200
            result = measure(net, sides[lo:hi].reshape(-1,2), xyz)
            row.update({k+"_"+label:v for k,v in result.items()})
        rows.append(row)
    if not rows:
        parser.error(f"No completed 10% or physics-only runs in {output / 'runs'}")
    with (output / "constraint_checks.csv").open("w", encoding="utf-8", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for g in dict.fromkeys(r["group"] for r in rows):
        print(g, {k:round(np.mean([r[k] for r in rows if r["group"]==g]),6)
                  for k in list(rows[0])[2:]})


if __name__ == "__main__":
    main()
