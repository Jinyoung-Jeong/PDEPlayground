"""Part C diagnostics. All calculations read the four completed 30k controls only.
Run python -B hw2/c30measure.py from PDEPlayground/. No training.
OpenAI Codex assisted with implementation and analysis.
"""
import os
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import json
import torch
import numpy as np

from c30data import GROUPS, OUT, END, STEPS, d, MM, DX, runs, save
from train import Field, predict, grid
import physics_loss as pl

SAMPLE = np.arange(d.FRAME_RATE, END+1, d.FRAME_RATE)  # physical seconds 1 ... 7
N = d.CFG["n"]
FREQ = np.fft.fftfreq(N) * N
RAD = np.hypot(FREQ[:, None], FREQ[None, :])
BANDS = {"low": RAD < 4, "mid": (RAD >= 4) & (RAD < 10), "high": RAD >= 10}
SELECTED = [500, 3000, 10000, 30000]


def fft(h):
    return np.fft.fft2(h.astype(np.float64), axes=(-2, -1), norm="ortho")


def spectrum(ref_fft, h):
    fitted = fft(h)
    energy = np.abs(ref_fft)**2
    error = np.abs(fitted - ref_fft)**2
    norms = []
    for name, mask in BANDS.items():
        a, b = fitted[:, mask].ravel(), ref_fft[:, mask].ravel()
        e, w = error[:, mask].sum(), energy[:, mask].sum()
        # No FFT bin weighting. Both signs of frequency are included symmetrically.
        norms.append(dict(band=name, rel_pct=100*np.sqrt(e / w),
                          fitted_norm_ratio=np.sqrt(np.sum(abs(a)**2) / w),
                          cosine=(a.conj()*b).real.sum() / np.sqrt(np.sum(abs(a)**2)*w),
                          ref_energy_pct=100*w / energy.sum(), sse_pct=100*e / error.sum(),
                          error_over_total_pct=100*np.sqrt(e / energy.sum())))
    assert np.isclose(sum(a["sse_pct"] for a in norms), 100)
    return norms


def centerline(frame):
    assert N % 2 == 0
    return frame[N//2-1:N//2+1].astype(float).mean(axis=0) * MM


def head(profile):
    """Descending side of the largest centerline peak. All lengths in mm."""
    p = int(profile.argmax())
    high = profile[p]
    def crossing(level):
        indices = np.flatnonzero(profile[p+1:] <= level)
        if not len(indices):
            return np.nan
        i = int(indices[0]) + p
        weight = (profile[i] - level) / (profile[i] - profile[i+1])
        return (i + .5 + weight) * DX
    x80, x20 = crossing(.8 * high), crossing(.2 * high)
    # A nonpositive peak or no downstream 20% crossing gives no identified front.
    ok = high > 0 and np.isfinite(x80 + x20)
    return dict(peak_mm=high, detected=int(ok), x50_mm=crossing(.5 * high) if ok else np.nan,
                width_mm=x20-x80 if ok else np.nan,
                slope=np.max(-np.diff(profile[p:])) / DX if ok else np.nan)


def masks(f, radius=1):
    wet = f >= d.WET
    shifts = range(-radius, radius+1)
    bits = [np.roll(wet, (j,i), axis=(-2,-1)) for j in shifts for i in shifts]
    front = np.logical_or.reduce(bits) & ~np.logical_and.reduce(bits)
    return {"front": front, "wet_interior": wet & ~front, "dry_exterior": ~wet & ~front,
            "wet": wet, "dry": ~wet, "thin": wet & (f < .10), "thick": f >= .10}


def locations(ref, pred, scaled, regions):
    err2 = (pred.astype(float) - ref)**2
    r2 = scaled.astype(float)**2
    vals = []
    for name, zone in regions.items():
        area, error, resid = zone.mean(), err2[zone].sum()/err2.sum(), r2[zone].sum()/r2.sum()
        vals.append(dict(region=name, n_cells=zone.sum(), area_pct=100*area,
                         sse_pct=100*error, residual_sq_pct=100*resid,
                         error_enrichment=error/area if area else np.nan,
                         residual_enrichment=resid/area if area else np.nan,
                         rmse_mm=MM*np.sqrt(err2[zone].mean()) if area else np.nan,
                         residual_rms=np.sqrt(r2[zone].mean()) if area else np.nan))
    for key in ("area_pct", "sse_pct", "residual_sq_pct"):
        np.testing.assert_allclose(sum(r[key] for r in vals if r["region"] in
            ("front", "wet_interior", "dry_exterior")), 100.)
    return vals


def rel_pct(ss, energy):
    return 100*np.sqrt(np.asarray(ss) / energy)


def comparison(group, seed, pred, ref, times):
    # Evaluate beyond 7 s only from existing predictions. No new PDE sites there.
    e2 = (pred.astype(float) - ref)**2
    per = e2.sum(axis=(1,2))
    energy = (ref.astype(float)**2).sum(axis=(1,2))
    frozen = (pred[END].astype(float) - ref[END:])**2
    fixed = np.full_like(per, np.nan)
    fixed[END:] = frozen.sum(axis=(1,2))
    assert fixed[END] == per[END]
    rows, phases = [], []
    for k in range(len(times)):
        rows.append(dict(group=group, seed=seed, time_s=times[k],
                         rel_pct=rel_pct(per[k], energy[k]), rmse_mm=MM*np.sqrt(per[k])/N,
                         frozen_pct=rel_pct(fixed[k], energy[k]), fvm_rms_mm=MM*np.sqrt(energy[k])/N,
                         fitted_rms_mm=MM*np.sqrt((pred[k].astype(float)**2).mean())))
    for label, idx in [("0s", [0]), ("0-1s", np.arange(1,21)), ("6-7s", np.arange(121,141)),
                       ("train_grid", d.TRAIN_FRAMES), ("7s",[END]), ("future", d.FUTURE_FRAMES),
                       ("10s", [d.LAST_FRAME])]:
        score = rel_pct(per[idx].sum(), energy[idx].sum())
        persistence = rel_pct(fixed[idx].sum(), energy[idx].sum())
        phases.append(dict(group=group, seed=seed, period=label, rel_pct=score,
                           rmse_mm=MM*np.sqrt(per[idx].mean())/N, frozen_pct=persistence,
                           delta_pp=score-persistence))
    return rows, phases


def residual(net, xyz):
    assert xyz[...,2].max() <= pl.T_END
    chunks = [(pl.T_SCALE * pl.strong(net, x)).detach().ravel() for x in xyz.reshape(-1,3).split(1024)]
    return torch.cat(chunks).reshape(xyz.shape[:-1]).numpy()


def load(net, path, step):
    net.load_state_dict(torch.load(path / f"model_{step:04}.pt", map_location="cpu", weights_only=True))


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    paths = runs()
    with np.load(d.OUT / "reference.npz") as z:
        data = dict(z)
    OUT.mkdir(parents=True, exist_ok=True)
    times, ref = data["times_s"], data["frames"]
    assert np.array_equal(times[SAMPLE], np.arange(1., 8.))
    net = Field("tanh").eval().requires_grad_(False)
    xyz = grid(data, "cpu")[SAMPLE]
    f = ref[SAMPLE]
    f_fft = fft(f)
    ref_masks = masks(f)
    ref_masks["front_wide"] = masks(f, 2)["front"]
    profile_ref = centerline(f[-1])
    profile_info = head(profile_ref)
    snapshots = {"ref": f[-1], "front": ref_masks["front"][-1]}
    raw_maps = {"ref": f[-1], "front": ref_masks["front"][-1]}
    specs, widths, regions, curves, phases, traces, timing, fitted = ([] for _ in range(8))
    for group in GROUPS:
        for seed in d.SEEDS:
            path = paths[group, seed]
            with np.load(path / "prediction.npz") as z:
                pred = z["frames"]
                np.testing.assert_allclose(z["times_s"], times)
            by_time, pooled = comparison(group, seed, pred, ref, times)
            curves.extend(by_time)
            phases.extend(pooled)
            stats = json.loads((path / "result.json").read_text(encoding="utf-8"))
            np.testing.assert_allclose(pooled[-2]["rel_pct"], stats["future"] * 100, rtol=1e-5)
            timing.append(dict(group=group, seed=seed, median_ms=stats["median_ms"],
                               mean_ms=stats["elapsed_s"]/30, elapsed_s=stats["elapsed_s"]))
            for step in (STEPS if group == "hybrid" else [30000]):
                load(net, path, step)
                p = predict(net, xyz).numpy()
                if step == 30000:
                    np.testing.assert_allclose(p, pred[SAMPLE], atol=2e-6)
                meta = dict(group=group, seed=seed, step=step)
                bands = spectrum(f_fft, p)
                specs.extend([dict(**meta, **a) for a in bands])
                ss = ((p.astype(float)-f)**2).sum()
                np.testing.assert_allclose(sum(a["error_over_total_pct"]**2 for a in bands),
                                           1e4 * ss / (f.astype(float)**2).sum(), rtol=1e-6)
                line = centerline(p[-1])
                props = head(line)
                shift = props["x50_mm"] - profile_info["x50_mm"]
                widths.append(dict(**meta, **props, **{"fvm_"+k:v for k,v in profile_info.items()},
                                   x50_shift_mm=shift, x50_abs_error_mm=abs(shift),
                                   slope_ratio=props["slope"]/profile_info["slope"],
                                   width_ratio=props["width_mm"]/profile_info["width_mm"]))
                if step in SELECTED:
                    snapshots[f"{group}_{seed}_{step}"] = p[-1]
                    traces.extend([dict(**meta, x_mm=(j+.5)*DX, pred_mm=v, fvm_mm=profile_ref[j])
                                   for j, v in enumerate(line)])
            r = residual(net, xyz)
            raw_maps[f"{group}_{seed}_r"] = r[-1]
            raw_maps[f"{group}_{seed}_err"] = (p[-1] - f[-1]) * MM
            for label, selection in (("1-7s", slice(None)), ("7s", -1)):
                fields = {name:mask[selection] for name, mask in ref_masks.items()}
                loc = locations(f[selection], p[selection], r[selection], fields)
                regions.extend(dict(group=group, seed=seed, period=label, **a) for a in loc)
                a, b = abs(p[selection].astype(float) - f[selection]), abs(r[selection].astype(float))
                da, db = a - a.mean(), b - b.mean()
                fitted.append(dict(group=group, seed=seed, period=label,
                    rmse_mm=np.sqrt((a**2).mean())*MM, residual_rms=np.sqrt((b**2).mean()),
                    error_residual_corr=(da*db).sum()/np.sqrt((da**2).sum()*(db**2).sum())))
            print(group, seed, "7s width and slope", props, "front", loc[0], flush=True)
    save("spectra", specs, ["group","step","band"])
    save("front", widths, ["group","step"])
    save("region", regions, ["group","period","region"])
    save("time", curves, ["group","time_s"])
    save("time_period", phases, ["group","period"])
    save("profile", traces, ["group","step","x_mm"])
    save("residual", fitted, ["group","period"])
    save("timing_logged", timing, ["group"])
    np.savez_compressed(OUT / "snapshots.npz", **snapshots)
    np.savez_compressed(OUT / "maps.npz", **raw_maps)


if __name__ == "__main__":
    main()
