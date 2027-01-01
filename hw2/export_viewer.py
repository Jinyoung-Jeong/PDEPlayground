"""Export the local HW2 viewer from study30. AI assistance: OpenAI Codex.

Run python -B hw2/export_viewer.py from the repository, optionally with
--partial while training is in progress. No network or PyTorch is needed.
"""
from __future__ import annotations

import argparse
import base64
import csv
import gzip
import json
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "artifacts" / "hw2_005"
OUT = REPO / "docs" / "hw2-data"
STEPS = (500, 2500, 5000, 10000, 15000, 20000, 25000, 30000)
GROUPS = ("mlp", "hybrid", "physics", "conditions", "improved", "box")
WEIGHT_GROUPS = {f"{kind}_w{p}": (kind, p/100)
                 for kind in ("strong", "box") for p in (10, 25, 50)}
ANCHORS = {"conditions": ("none", 0.), "hybrid": ("strong", 1.), "box": ("box", 1.)}
COMPARISON = ("hybrid", "improved", "box")
MEASURES = ("interp_pct", "future_pct", "x50_mm", "abs_x50_mm", "width_mm",
            "wet_rmse_mm", "dry_rmse_mm", "volume_max_pct")


def publish(path, content):
    """Ensure opening the viewer while it is being updated is safe."""
    if path.exists() and path.read_bytes() == content.encode("ascii"):
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(content, encoding="ascii")
    tmp.replace(path)


def encode(values):
    """Store signed int16 finite differences in x, y, t as gzip byte planes."""
    scale = (float(np.max(np.abs(values))) or 1) / 32767
    delta = np.rint(values / scale).astype("<i2")
    for axis in (2, 1, 0):
        delta = np.diff(delta, axis=axis, prepend=np.int16(0))
    zz = ((delta << 1) ^ (delta >> 15)).astype("<u2")
    planes = zz.view("u1").reshape(-1, 2).T.tobytes()
    zipped = gzip.compress(planes, compresslevel=6, mtime=0)
    return scale, base64.b64encode(zipped).decode("ascii")


def write_movie(key, values):
    if values.shape not in ((41, 96, 96), (201, 96, 96)) or not np.isfinite(values).all():
        raise ValueError(f"{key} requires 41 or 201 finite maps on the 96² grid")
    scale, payload = encode(values)
    path = OUT / f"{key}.js"
    publish(path, f'window.hw2Movie("{key}",{len(values)},{scale},"{payload}");\n')
    return path.stat().st_size


def relative(p, h, axes=None):
    # Always normalize by FVM. No display quantization or clipping enters here.
    return np.sqrt(np.sum((p-h)**2, axis=axes) / np.sum(h**2, axis=axes))


def final_metrics(pred, ref, train, held, future):
    t = train[:, None]
    y, x = np.divmod(held, ref.shape[-1])
    return {
        "interp": float(relative(pred[t, y, x], ref[t, y, x])),
        "future": float(relative(pred[future], ref[future])),
    }


def comparison(folder, index):
    """Cross-check summary statistics against all three signed-field exports."""
    with (folder / "summary.csv").open(encoding="utf-8-sig", newline="") as source:
        summaries = {row["group"]: row for row in csv.DictReader(source)}
    with (folder / "cost_summary.csv").open(encoding="utf-8-sig", newline="") as source:
        costs = {row["metric"]: row for row in csv.DictReader(source)}
    with (folder / "local_summary.csv").open(encoding="utf-8-sig", newline="") as source:
        budgets = {row["group"]: row for row in csv.DictReader(source)
                   if row["period"] == "train" and int(row["cells"]) == 4 and row["zone"] == "all"}
    reference = {k: float(summaries["hybrid"]["ref_" + k]) for k in ("x50_mm", "width_mm")}
    result = {}
    for group in COMPARISON:
        runs = [r for r in index if r["group"] == group and r["percent"] == 10]
        if sorted(r["seed"] for r in runs) != [17, 29, 43]:
            raise ValueError(f"Expected all three 10% seeds for {group}")
        row = summaries[group]
        values = {k: [float(row[k]), float(row[k + "_sd"])] for k in MEASURES}
        for k in reference:
            np.testing.assert_allclose(reference[k], float(row["ref_" + k]))
        values["flux_rms"] = [float(budgets[group][k]) for k in ("flux_rms", "flux_rms_sd")]
        cost = costs[group + "_ms"]
        values["cpu_ms"] = [float(cost["mean"]), float(cost["sd"])]
        if not all(np.isfinite([m, sd]).all() and min(m, sd) >= 0 for m, sd in values.values()):
            raise ValueError(f"Invalid 10% comparison for {group}")
        for metric in ("interp", "future"):
            errors = np.array([r[metric] for r in runs]) * 100
            np.testing.assert_allclose(values[metric + "_pct"],
                                       [errors.mean(), errors.std(ddof=1)], atol=1e-5)
        result[group] = values
    return result, reference


def weighted_items(folder, records):
    """Add 18 fits. The shared zero and the two unit-weight fits already exist."""
    items = json.loads((folder / "manifest.json").read_text(encoding="utf-8-sig"))
    groups = {**ANCHORS, **WEIGHT_GROUPS}
    keys = [(row["group"], row["percent"], row["seed"]) for row in items]
    expected = [(group, 10, seed) for group in groups for seed in (17, 29, 43)]
    if sorted(keys) != sorted(expected):
        raise ValueError("Expected nine matched conditions, each at 10% with three seeds")
    previous = {(r["group"], r["percent"], r["seed"]): r for r in records}
    for key, row in zip(keys, items):
        group = row["group"]
        if groups[group] != (row["residual"], row["pde_weight"]):
            raise ValueError(f"Wrong PDE weight or residual for {key}")
        if group in ANCHORS:
            if key not in previous or any(previous[key][k] != row[k] for k in ("path", "films")):
                raise ValueError(f"Unmatched existing fit for {key}")
        else:
            yield row


def weight_comparison(folder, index):
    """Validate sensitivity summaries against independent exports of the three runs."""
    def read(name):
        with (folder / name).open(encoding="utf-8-sig", newline="") as source:
            return list(csv.DictReader(source))

    groups = {**ANCHORS, **WEIGHT_GROUPS}
    summary = read("summary.csv")
    if sorted(r["group"] for r in summary) != sorted(groups):
        raise ValueError("Expected one weight summary per group")
    grads = {(r["residual"], float(r["pde_weight"])): r
             for r in read("grad_phases_summary.csv") if r["phase"] == "late"}
    result = {}
    for row in summary:
        group = row["group"]
        key = (row["residual"], float(row["pde_weight"]))
        if groups[group] != key:
            raise ValueError(f"Invalid weight summary for {group}")
        runs = [r for r in index if r["group"] == group and r["percent"] == 10]
        if sorted(r["seed"] for r in runs) != [17, 29, 43]:
            raise ValueError(f"Expected three seeds for {group}")
        values = {k: [float(row[k]), float(row[k + "_sd"])] for k in (
            "interp_pct", "future_pct", "interp_wet_interior_bias_mm", "width_mm",
            "future_dry_exterior_false_wet_pct", "volume_max_pct")}
        if key[1]:
            for metric in ("median_cos", "weighted_ratio"):
                values[metric] = [float(grads[key][metric + suffix]) for suffix in ("_mean", "_sd")]
        for metric in ("interp", "future"):
            errors = np.array([r[metric] for r in runs]) * 100
            np.testing.assert_allclose(values[metric + "_pct"],
                                       [errors.mean(), errors.std(ddof=1)], atol=1e-5)
        if any(not np.isfinite([mean, sd]).all() or sd < 0 for mean, sd in values.values()):
            raise ValueError(f"Invalid weight comparison for {group}")
        result[group] = values
    return result


def export(partial):
    with np.load(DATA / "reference.npz") as f:
        ref, times, display = f["frames"], f["times_s"], f["viewer_frames"]
        train, held, future = f["train_frames"], f["interp_idx"], f["future_frames"]
    if (ref.shape != (201, 96, 96) or not np.array_equal(times, np.arange(201)/20)
            or not np.array_equal(display, np.arange(0, 201, 5))
            or not np.array_equal(train, np.arange(1, 141))
            or not np.array_equal(future, np.arange(141, 201))
            or held.shape != (140, 1000)):
        raise ValueError("Expected the 20 Hz HW2 training and test split")
    manifest = DATA / "study30" / "manifest.json"
    records = json.loads(manifest.read_text(encoding="utf-8-sig"))
    OUT.mkdir(exist_ok=True)
    integral = manifest.parent / "integral"
    extra = integral / "manifest.json"
    if extra.is_file():
        added = json.loads(extra.read_text(encoding="utf-8-sig"))
        if sorted((r["group"], r["percent"], r["seed"]) for r in added) != [
                ("box", 10, s) for s in (17, 29, 43)]:
            raise ValueError("Expected the three matched 10% integral runs")
        records.extend(added)
        # The independent 39-fit manifest and the original viewer index stay available.
        prior = OUT / "index.js"
        backup = integral / "previous_index.js"
        if prior.exists() and not backup.exists():
            original = prior.read_bytes()
            if b'"group":"box"' not in original:
                with backup.open("xb") as stream:
                    stream.write(original)
    weights = manifest.parent / "weights"
    if (weights / "manifest.json").is_file():
        records.extend(weighted_items(weights, records))
        prior = OUT / "index.js"
        backup = weights / "previous_index.js"
        if prior.exists() and not backup.exists():
            original = prior.read_bytes()
            catalog = json.loads(original.split(b"window.hw2Index=", 1)[1].strip().rstrip(b";"))
            if len(catalog["runs"]) == 42 and not catalog["missing"]:
                with backup.open("xb") as stream:
                    stream.write(original)
    base = ref[display]
    total = write_movie("fvm", ref)
    index, missing, seen = [], [], set()
    for item in records:
        group, percent, seed = item["group"], int(item["percent"]), int(item["seed"])
        name = f"{group}_{percent}_{seed}"
        if (group not in GROUPS and group not in WEIGHT_GROUPS) or name in seen:
            raise ValueError(f"Unsupported/duplicate manifest entry {name}")
        seen.add(name)
        root, films = Path(item["path"]), Path(item["films"])
        run = dict(group=group, percent=percent, seed=seed, steps=[])
        for step in STEPS:
            key = f"{name}_{step}"
            if step == STEPS[-1]:
                source = root / "prediction.npz"
                if not source.exists():
                    missing.append(key)
                    continue
                with np.load(source) as f:
                    p = f["frames"].astype(np.float64, copy=False).reshape(ref.shape)
                    if not np.array_equal(f["times_s"], times) or not np.isfinite(p).all():
                        raise ValueError(f"Invalid prediction {name}")
                run.update(final_metrics(p, ref, train, held, future))
                curve = relative(p, ref, (1, 2))
                maps = p
            else:
                source = films / f"step_{step:04}.json"
                if not source.exists():
                    source = root / source.name
                if not source.exists():
                    missing.append(key)
                    continue
                try:
                    film = json.loads(source.read_bytes())
                except json.JSONDecodeError:  # A snapshot may still be writing
                    if not partial:
                        raise
                    missing.append(key)
                    continue
                if (film["step"] != step or film["seed"] != seed
                        or not np.array_equal(film["times_s"], times[display])):
                    raise ValueError(f"Wrong checkpoint metadata for {key}")
                maps = np.asarray(film["frames"], dtype=np.float64).reshape(base.shape)
                curve = relative(maps, base, (1, 2))
            total += write_movie(key, maps)
            run["steps"].append(dict(step=step, key=key, curve=curve.tolist()))
        if run["steps"]:
            config = json.loads((root / "config.json").read_bytes())
            if config["seed"] != seed or config["percent"] != percent:
                raise ValueError(f"Wrong configuration for {name}")
            if group == "box" and (config["group"] != "box" or config["residual"] != "box"
                                   or config["updates"] != 30000 or config["labels"] != 5600
                                   or config["activation"] != "tanh"):
                raise ValueError(f"Expected the matched integral configuration for {name}")
            if group in WEIGHT_GROUPS:
                expected = dict(group=group, labels=5600, updates=30000, activation="tanh",
                                residual=item["residual"], pde_weight=item["pde_weight"],
                                observed_frames=140, ic_bc=1, train_end_s=7, hidden=[128, 128],
                                optimizer="Adam", batch_size=256, scheduler="cosine",
                                start_lr=1e-3, end_lr=1e-4)
                if any(config.get(k) != v for k, v in expected.items()):
                    raise ValueError(f"Wrong configuration for the paired run {name}")
                run.update(pde_weight=config["pde_weight"])
            run.update(labels=config["labels"], residual=config["residual"],
                       activation=config["activation"], updates=config["updates"])
            index.append(run)
    if not index or (missing and not partial):
        raise RuntimeError(f"{len(missing)} missing snapshots, e.g. {missing[:4]}. "
                           "Pass --partial to preview a study in progress.")
    catalog = dict(runs=index, missing=len(missing), steps=STEPS)
    if extra.is_file() and not any(k.startswith(tuple(g + "_10_" for g in COMPARISON)) for k in missing):
        if not partial or all((integral / f).is_file() for f in ("summary.csv", "cost_summary.csv", "local_summary.csv")):
            catalog["comparison"], catalog["frontFVM"] = comparison(integral, index)
    if (weights / "manifest.json").is_file() and not missing:
        if not partial or all((weights / f).is_file() for f in ("summary.csv", "grad_phases_summary.csv")):
            catalog["weightComparison"] = weight_comparison(weights, index)
    data = json.dumps(catalog, separators=(",", ":"), allow_nan=False)
    publish(OUT / "index.js", f"window.hw2Index={data};\n")
    count = sum(len(run["steps"]) for run in index)
    print(f"{len(index)} runs, {count} predictions, {len(missing)} missing, "
          f"{(total+len(data))/1e6:.2f} MB. Open docs/index.html#hw2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Export available snapshots")
    export(parser.parse_args().partial)
