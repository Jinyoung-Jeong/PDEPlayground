"""Summarize completed runs and bundle an offline viewer with HW1's map renderer."""
# AI use: OpenAI Codex assisted with the analysis and visualization.
import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import design as d
else:
    import design as d


def packed(h):
    # Signed display samples only. All reported metrics use the original arrays.
    h = h[d.VIEWER_FRAMES].astype(float)
    scale = np.abs(h).max() / 32767
    z = np.rint(h / scale).astype("<i2")
    assert np.max(np.abs(h - z * scale)) <= scale * .50001
    return {"scale": float(scale), "encoded": base64.b64encode(z.tobytes()).decode("ascii")}


def rollup(activation=d.DEFAULT_ACTIVATION, *, write=True):
    output = d.output_dir(activation)
    with np.load(d.OUT / "reference.npz") as z:
        arrays = {k:z[k] for k in ("frames", "interp_idx")}
    groups = {}
    for path in sorted((output / "runs").glob("*/result.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        cfg = json.loads(path.with_name("config.json").read_text(encoding="utf-8"))
        if cfg["activation"] != activation or r.get("activation", "tanh") != activation:
            raise ValueError(f"Incorrect activation in {path}")
        with np.load(path.with_name("prediction.npz")) as z:
            r.update(d.matched_windows(z["frames"], arrays))
        groups.setdefault((r["group"], r["percent"], r["observed_frames"]), []).append((r,path.parent))
    summaries, fields = [], []
    priority = ["mlp","conditions","physics","hybrid","box"]
    order = sorted(groups, key=lambda k:(k[2] not in (0, 140), priority.index(k[0]), -k[1], -k[2]))
    for g,p,t in order:
        pairs = groups[g,p,t]
        if sorted(r["seed"] for r,_ in pairs) != sorted(d.SEEDS):
            continue
        row = {"activation":activation, "group":g, "percent":p, "observed_frames":t,
               "labels":pairs[0][0]["labels"], "seeds":len(pairs)}
        for key in ("interp","future","query","final_l2","max_volume_error","negative_mass",
                    "negative_fraction","tip_valid_fraction","elapsed_s","median_ms","val",
                    "matched_late","matched_future"):
            vals = [r[key] for r,_ in pairs]
            row[key] = float(np.mean(vals))
            row[key+"_sd"] = float(np.std(vals, ddof=1))
        row["target_hits"] = sum(r["target_step"] is not None for r,_ in pairs)
        row["plateaus"] = sum(r["plateau_step"] is not None for r,_ in pairs)
        summaries.append(row)
        run = next(path for r,path in pairs if r["seed"]==17)
        series = np.genfromtxt(run / "diagnostics.csv", delimiter=",", names=True)
        with np.load(run / "prediction.npz") as z:
            fields.append(dict(**row, **packed(z["frames"]),
                               errors=series["rel_l2"].tolist(), volumes=series["volume_error"].tolist()))
    if not summaries:
        raise ValueError("No complete paired runs")
    if write:
        with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summaries[0]))
            w.writeheader()
            w.writerows(summaries)
    return fields


def build(activation=d.DEFAULT_ACTIVATION, compare=False):
    fields = rollup(activation)
    if compare:
        other = "tanh" if activation == "silu" else "silu"
        def key(f):
            return f["group"], f["percent"], f["observed_frames"]
        paired = {key(f):f for f in rollup(other, write=False)}
        for f in fields:
            f["paired"] = paired[key(f)]
    with np.load(d.OUT / "reference.npz") as data:
        ref = data["frames"]
        assert len(ref) == 201 and (ref >= 0).all()
        f = ref[d.FUTURE_FRAMES]
        base = float(np.sqrt(np.sum((f-ref[140])**2) / np.sum(f**2)))
        ref_encoded = packed(ref)
    spec = dict(reference=ref_encoded, fields=fields, frozen=base)
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    charts = (d.ROOT / "docs" / "charts.js").read_text(encoding="utf-8")
    doc = template.replace("/*HW1_PLOTS*/", charts).replace("/*HW2_FIELDS*/", json.dumps(spec, allow_nan=False))
    path = d.output_dir(activation) / "viewer.html"
    path.write_text(doc, encoding="utf-8")
    print(f"{len(fields)} conditions, {len(fields)*len(d.SEEDS)} runs. Viewer {path.stat().st_size/1e6:.2f} MB")
    for r in fields:
        print(r["group"], r["percent"], r["observed_frames"],
              *(round(100*r[v], 2) for v in ("interp","future","query","final_l2","tip_valid_fraction")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activation", choices=d.ACTIVATIONS, default=d.DEFAULT_ACTIVATION)
    parser.add_argument("--compare", action="store_true", help="Include the other activation on the same splits.")
    args = parser.parse_args()
    build(args.activation, args.compare)
