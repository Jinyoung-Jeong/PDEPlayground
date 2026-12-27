"""Compare JavaScript, NumPy and the flat exact solution on the same grids.

Run python tests/verify.py to check the committed benchmark. Only the optional
--write flag regenerates docs/benchmark.js. Requires Python 3, NumPy and Node.
"""

# AI use: OpenAI Codex assisted with the verification and comparison scripts.
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "physics"))
import gravity_current as gc


def relative_l2(field, reference):
    """Equal-area cell weights cancel on a uniform grid."""
    return float(np.sqrt(np.sum((field-reference)**2) / np.sum(reference**2)))


def restrict(field, n):
    """Project m² cell averages onto n² cells by area overlap, even for 256→96."""
    m = field.shape[0]
    i, j = np.arange(n)[:, None], np.arange(m)[None, :]
    # Endpoints on a common integer grid with n*m intervals.
    left = np.maximum(i*m, j*n)
    right = np.minimum((i+1)*m, (j+1)*n)
    weights = np.maximum(0, right-left) / m
    coarse = weights @ field @ weights.T
    np.testing.assert_allclose(coarse.mean(), field.mean(), atol=1e-14, rtol=1e-13)
    return coarse


def check_drawings():
    """Catch volume loss at initialization, before the first solver step."""
    x, y = gc.centers(128)
    for center in (30, 0):
        # Integer pixel coordinates. Center 0 exercises the periodic corner.
        dx = (128*x-center+64) % 128 - 64
        dy = (128*y-center+64) % 128 - 64
        disk = ((dx**2 + dy**2) < 2**2).astype(float)
        volumes = []
        for n in (64, 96, 128, 151):
            field = gc.initial(n=n, shape="custom", custom=disk)
            assert field.min() >= 0 and field.max() <= 1
            np.testing.assert_allclose(field, restrict(disk, n), atol=1e-14)
            volumes.append(gc.L**2 * gc.H * 1e6 * field.mean())
        np.testing.assert_allclose(volumes, 0.1171875, rtol=1e-13)
        compare(dict(n=96, shape="custom", custom=disk.ravel().tolist()))
        print(f"Disk ({center},{center}) volume on 64, 96, 128, 151 grids: {volumes[0]:.8f} mL")


THRESHOLD = 0.08e-3 / gc.H  # report 0.08 mm as scaled thickness


def exact_radius_cm(radius, nu, t=1):
    """Radius at the threshold in the flat continuous similarity solution."""
    _, b = gc.coefficients(angle=0, nu=nu)
    tau = 1 + 16*b*t/(3*radius**2)
    return 100*gc.L*radius*tau**0.125*math.sqrt(max(0, 1-THRESHOLD**3*tau**0.75))


def downslope_cm(frames):
    """Rightmost qualifying cell face, for a dry cap clear of periodic seams."""
    mask = np.any(frames >= THRESHOLD, axis=1)
    assert mask.any(axis=1).all() and not mask[:, [0, -1]].any()
    n = mask.shape[-1]
    last = n - mask[:, ::-1].argmax(axis=1)
    return 100*gc.L*last/n


def compare(options):
    """Compare all 41 browser snapshots with a fresh NumPy calculation."""
    raw = subprocess.check_output(
        ["node", str(ROOT / "tests" / "solver.cjs"), "--fields"],
        input=json.dumps(options).encode("utf-8"),
    )
    header, binary = raw.split(b"\n", 1)
    meta = json.loads(header)
    n = meta["n"]
    fields = np.frombuffer(binary, dtype=np.float64).reshape(42, n, n)
    calculated = gc.solve(**options)
    for key in ("A", "B", "min"):
        np.testing.assert_allclose(meta[key], calculated[key], rtol=1e-12, atol=1e-14)
    assert meta["steps"] == calculated["steps"]
    assert calculated["min"] >= 0 and calculated["drift"] < 1e-11
    discrepancy = abs(calculated["frames"] - fields[:41]).max()
    if discrepancy > 1e-11:
        raise AssertionError(f"JS/NumPy discrepancy: {discrepancy}")
    if options.get("shape") == "cap":
        # Compare every saved front diagnostic against the NumPy trajectories.
        area = np.mean(calculated["frames"] >= THRESHOLD, axis=(1, 2))
        radii = 100*gc.L*np.sqrt(area/math.pi)
        expected = [exact_radius_cm(options.get("radius", 0.135), options.get("nu", 2000), k/40)
                    for k in range(41)]
        np.testing.assert_allclose(meta["radiusCm"], radii, rtol=1e-12)
        np.testing.assert_allclose(meta["exactRadiusCm"], expected, rtol=1e-12)
        np.testing.assert_allclose(meta["xCm"], downslope_cm(calculated["frames"]), rtol=1e-12)
    ref = gc.exact(n=n, nu=options.get("nu", 2000), radius=options.get("radius", 0.135))
    np.testing.assert_allclose(fields[41], ref, atol=1e-13, rtol=1e-13)
    return meta, fields[:41], fields[41], discrepancy


def check_transport():
    """Test the sign of advection and time scaling independently of a fine grid."""
    seed = np.zeros((4, 4))
    seed[1, -1] = 1.0
    for angle in (0, 24):
        meta, frames, _, _ = compare(dict(n=4, shape="custom", angle=angle,
                                          nu=2000, custom=seed.ravel().tolist()))
        # Over 0.025 scaled time, the pulse takes one step across a periodic face.
        # Symmetric diffusion cancels in the difference between its two neighbors.
        assert meta["steps"] == 40
        measured = frames[1, 1, 0] - frames[1, 1, 2]
        expected = 9.81 * 0.004**2 * 10 * math.sin(math.radians(angle))
        expected *= 0.025 / (3 * 0.002 * 0.20 * 0.25)
        np.testing.assert_allclose(measured, expected, atol=1e-14, rtol=1e-13)
        print(f"Direction at {angle} deg, downstream minus upstream: {measured:.6f}")

    # Doubling viscosity halves both flux terms. The saved times can cause
    # slightly different step partitions even at the same effective time.
    base = dict(n=96, angle=24, radius=0.135, shape="cap")
    _, fast, _, _ = compare(dict(base, nu=2000))
    _, slow, _, _ = compare(dict(base, nu=4000))
    tips = downslope_cm(np.stack([fast[20], slow[40]]))
    gap = relative_l2(slow[40], fast[20])
    np.testing.assert_allclose(tips, 11.875, atol=1e-12)
    assert gap < 5e-5
    print(f"Viscosity scaling, tips {tips[0]:.3f} / {tips[1]:.3f} cm, field gap {gap:.6%}")


def benchmark():
    """Use the same discretization in independent code at higher resolution."""
    config = dict(angle=24, nu=2000, radius=0.135, shape="cap")
    ref_n = 256
    reference = gc.solve(n=ref_n, **config)
    assert reference["min"] >= 0 and reference["drift"] < 1e-11
    exact_radius = exact_radius_cm(config["radius"], config["nu"])
    result = dict(**config, t=1, refN=ref_n, A=reference["A"], B=reference["B"],
                  exactRadiusCm=exact_radius,
                  refXCm=float(downslope_cm(reference["frames"])[-1]), rows=[])
    bases = {"tail": 0.0, "prewet": 0.1}
    excess_ref = {}
    for shape, base in bases.items():
        run = gc.solve(**dict(config, shape=shape, n=ref_n))
        assert run["min"] >= base - 1e-13 and run["drift"] < 1e-11
        excess_ref[shape] = run["frames"][-1] - base
    print(f"NumPy inclined reference: {ref_n} squared, {reference['steps']} steps")
    print("  n   steps    drift     min     flat L2      inclined L2   max abs(JS-Python)")
    for n in (64, 96, 128):
        meta, inclined, _, di = compare(dict(config, n=n))
        _, flat, exact, df = compare(dict(config, angle=0, n=n))
        trajectory = downslope_cm(inclined)
        assert np.all(np.diff(trajectory) >= 0)
        if n == 96:
            np.testing.assert_allclose(trajectory[::20], [8.75, 11.875, 20*65/96])
        area = np.mean(flat[-1] >= THRESHOLD)
        radius_cm = 100*gc.L*math.sqrt(area/math.pi)
        coarse_ref = restrict(reference["frames"][-1], n)
        row = dict(n=n, steps=meta["steps"], drift=meta["drift"], min=meta["min"],
                   flatError=relative_l2(flat[-1], exact),
                   inclinedError=relative_l2(inclined[-1], coarse_ref),
                   radiusCm=radius_cm, radiusError=abs(radius_cm/exact_radius-1),
                   xCm=float(trajectory[-1]))
        for shape, base in bases.items():
            frames = gc.solve(**dict(config, shape=shape, n=n))["frames"]
            row[shape+"Error"] = relative_l2(frames[-1]-base, restrict(excess_ref[shape], n))
        result["rows"].append(row)
        print(f"{n:3d}   {row['steps']:4d}   {row['drift']:.2e}  {row['min']:.1f}    "
              f"{row['flatError']:.6%}     {row['inclinedError']:.6%}       {max(di, df):.2e}")
    print("  n  flat radius(cm)   radius gap  24deg x(cm)   mound gap   prewet gap")
    for row in result["rows"]:
        print(f"{row['n']:3d}       {row['radiusCm']:.6f}     {row['radiusError']:.5%}"
              f"     {row['xCm']:.6f}    {row['tailError']:.5%}   {row['prewetError']:.5%}")
    assert all(row["radiusError"] < 0.03 for row in result["rows"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update docs/benchmark.js")
    args = parser.parse_args()
    subprocess.run(["node", str(ROOT / "tests" / "solver.cjs")], check=True)
    check_drawings()
    check_transport()
    brush = np.zeros((128, 128))
    brush[97:111, 20:46] = 0.83
    brush[22:48, 124:] = 0.52  # Exercise transport across the periodic seam.
    compare(dict(n=96, shape="custom", custom=brush.ravel().tolist()))
    compare(dict(n=64, nu=1000, angle=45, shape="twin"))
    compare(dict(n=64, nu=5000, angle=12, shape="gaussian"))
    compare(dict(n=96, shape="prewet"))
    compare(dict(n=96, shape="tail"))
    result = benchmark()
    path = ROOT / "docs" / "benchmark.js"
    marker = "globalThis.Benchmark = "
    if args.write:
        note = ("// AI use: OpenAI Codex assisted with verification.\n"
                "// Generated by python tests/verify.py --write. Errors are fractions.\n"
                "// Flat: exact cap. Inclined: 256^2 NumPy field projected by cell overlap.\n"
                "// Front: 0.08 mm threshold. Flat equal-area radius, inclined right cell face.\n"
                "// Mound errors: excess thickness vs each shape's own 256^2 solution.\n")
        path.write_text(note + marker + json.dumps(result, indent=2) + ";\n", encoding="utf-8")
    else:
        saved = json.loads(path.read_text(encoding="utf-8").split(marker)[1].rstrip(";\n "))
        assert saved.keys() == result.keys()
        for key in result.keys() - {"rows"}:
            if isinstance(result[key], float):
                np.testing.assert_allclose(saved[key], result[key], atol=1e-14, rtol=1e-12)
            else:
                assert saved[key] == result[key]
        assert len(saved["rows"]) == len(result["rows"])
        for old, new in zip(saved["rows"], result["rows"]):
            for key, value in new.items():
                np.testing.assert_allclose(old[key], value, atol=1e-13, rtol=1e-10)
    print("Cross-language and benchmark checks passed.")


if __name__ == "__main__":
    main()
