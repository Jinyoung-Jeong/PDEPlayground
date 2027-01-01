"""Six HW2 diagnostics for the paired 10% / seed 17 runs, with no model updates.

Run python hw2/pathologies.py to analyze the default fits up to 7 s.
Use --activation silu for the SiLU runs stored in a separate folder.
After freezing the intervention, add --include-future for the full time plot.
"""
# AI use: OpenAI Codex assisted with diagnostics and the plots.
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

if __package__:
    from .design import OUT, TRAIN_FRAMES, WET, DEFAULT_ACTIVATION, output_dir
else:
    from design import OUT, TRAIN_FRAMES, WET, DEFAULT_ACTIVATION, output_dir


K = TRAIN_FRAMES[-1]
TERMS = ("data", "ic", "bc", "pde")
ACTIVATIONS = {"silu": "SiLU", "tanh": "Tanh"}


def run_path(activation, group):
    """Validate the fitted architecture before loading any checkpoint or diagnostics."""
    run = output_dir(activation) / "runs" / f"{group}_p10_t140_s17"
    if not (run / "result.json").is_file():
        raise FileNotFoundError(f"Waiting for a complete run in {run}")
    config = json.loads((run / "config.json").read_text(encoding="utf-8-sig"))
    if config.get("activation", "").lower() != activation:
        raise ValueError(f"Expected {activation} in {run}, found {config.get('activation')}")
    return run


def residual_map(activation):
    """Evaluate the unweighted, dimensionless strong residual at cell centers."""
    import torch
    if __package__:
        from .train import Field
        from .physics_loss import strong
    else:
        from train import Field
        from physics_loss import strong

    torch.set_num_threads(1)
    pinn = run_path(activation, "hybrid")
    field = Field(activation=activation)
    field.load_state_dict(torch.load(pinn / "model_5000.pt", map_location="cpu", weights_only=True))
    field.eval().requires_grad_(False)
    with np.load(OUT / "reference.npz") as ref:
        grid = ref["axis"]
        x, y = np.meshgrid(grid, grid)
        xyz = np.stack((x, y, np.full_like(x, ref["t"][K])), -1)
    z = torch.tensor(xyz.reshape(-1, 3), dtype=torch.float32)
    with np.load(pinn / "prediction.npz") as pred:
        np.testing.assert_allclose(field(z).numpy().reshape(x.shape), pred["frames"][K], atol=3e-6)
    r = torch.cat([strong(field, q).detach() for q in z.split(1024)]).numpy().reshape(x.shape)
    if not np.isfinite(r).all():
        raise ValueError("Nonfinite residual")
    np.savetxt(sys.stdout, r, fmt="%.10e")


def read_table(path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=float)


def diagnostics(include_future, activation=DEFAULT_ACTIVATION):
    out_dir = output_dir(activation)
    pinn, plain, control = (run_path(activation, g) for g in ("hybrid", "mlp", "conditions"))
    # Keep the Torch and Matplotlib runtimes in separate processes.
    raw = subprocess.check_output([sys.executable, str(Path(__file__).resolve()),
                                   "--residual", "--activation", activation])
    resid = np.loadtxt(raw.splitlines())
    with np.load(OUT / "reference.npz") as ref:
        seconds, x = ref["times_s"], ref["axis"] * float(ref["L"]) * 100
        scale = float(ref["H"]) * 1000  # mm
        target = ref["frames"][:K+1]
    with np.load(pinn / "prediction.npz") as output:
        pred = output["frames"][K].astype(float)
    with np.load(plain / "prediction.npz") as output:
        mlp = output["frames"][K].astype(float)
    assert target.shape[1:] == pred.shape == mlp.shape == resid.shape
    history = read_table(pinn / "history.csv")
    grad = history[np.isfinite(history["grad_pde"])]
    times = [read_table((run / "diagnostics.csv")) for run in (pinn, plain)]
    count = len(seconds) if include_future else K + 1
    errors = np.array([t["rel_l2"][:count] for t in times])
    cost = [json.loads((run / "result.json").read_text())["median_ms"]
            for run in (plain, control, pinn)]

    # Relative spectral L2 error, normalized by FVM energy in each band.
    sel = np.flatnonzero(np.isin(seconds, np.arange(1, 8)))
    truth = target[sel]
    norm0 = np.abs(np.fft.fft2(truth))**2
    freq = np.fft.fftfreq(len(x)) * len(x)
    radius = np.hypot(freq[None, :], freq[:, None])
    masks = [radius < 4, (radius >= 4) & (radius < 10), radius >= 10]
    bands = []
    for step in grad["step"].astype(int):
        snapshot = json.loads((pinn / f"step_{step:04}.json").read_text())
        if snapshot.get("activation", activation).lower() != activation:
            raise ValueError(f"Activation mismatch in snapshot at step {step}")
        view = np.asarray(snapshot["times_s"])
        selected = np.flatnonzero(np.isin(view, seconds[sel]))
        np.testing.assert_allclose(view[selected], seconds[sel])
        fields = np.asarray([snapshot["frames"][k] for k in selected]).reshape(truth.shape)
        norm = np.abs(np.fft.fft2(fields - truth))**2
        bands.append([np.sqrt(norm[:, mask].sum()/norm0[:, mask].sum()) for mask in masks])
    bands = np.asarray(bands)
    # 3x3 stencil straddling the HW1 thickness threshold, with periodic boundaries.
    wet = target[K] >= WET
    neighbors = np.stack([np.roll(wet, (a, b), (0, 1)) for a in (-1, 0, 1) for b in (-1, 0, 1)])
    edge = neighbors.any(0) & ~neighbors.all(0)
    def fraction(values):
        return np.sum(values[edge]**2) / np.sum(values**2)
    j = len(x) // 2
    profiles = np.array([a[j-1:j+1].mean(axis=0)*scale for a in (target[K], mlp, pred)])
    steepness = -np.diff(profiles, axis=1).min(axis=1) / ((x[1]-x[0])*10)

    summary = dict(edge_area=edge.mean(), edge_relative_sse=fraction(pred-target[K]),
                   edge_relative_residual_energy=fraction(resid),
                   slope_fvm=steepness[0], slope_mlp=steepness[1], slope_hybrid=steepness[2],
                   ms_mlp=cost[0], ms_conditions=cost[1], ms_hybrid=cost[2],
                   l2_1s=errors[0, sel[0]], l2_7s=errors[0, K],
                   training_l2_min=errors[0, :K+1].min(),
                   training_l2_min_s=seconds[errors[0, :K+1].argmin()])
    for term in TERMS:
        summary["grad_median_"+term] = np.median(grad["grad_"+term])
    for i, name in enumerate(("low","mid","high")):
        summary["spectral_0500_"+name], summary["spectral_5000_"+name] = bands[[0, -1], i]
    print(json.dumps(summary, indent=2), flush=True)
    with (out_dir/"pathologies.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    packed = np.column_stack([grad["step"], bands] + [grad["grad_"+term] for term in TERMS])
    np.savetxt(out_dir/"pathologies_steps.csv", packed, delimiter=",", comments="",
               header="step,spectral_low,spectral_mid,spectral_high,grad_data,grad_ic,grad_bc,grad_pde")
    xx, yy = np.meshgrid(x, x)
    local = np.column_stack([a.ravel() for a in (xx, yy, resid, scale*(pred-target[K]), edge)])
    np.savetxt(out_dir/"pathologies_local.csv", local, delimiter=",", comments="",
               header="x_cm,y_cm,pde_residual_7s,pred_minus_fvm_mm_7s,edge_mask")
    draw(x, seconds[:count], grad, bands, resid, wet, profiles, errors, cost, activation)
    draw_local(x, resid, scale*(pred-target[K]), edge, summary, activation)


def draw(x, seconds, grad, bands, resid, wet, profiles, errors, cost, activation):
    if __package__:
        from .figures import plt, INK, BLUE, RUST, SOFT
    else:
        from figures import plt, INK, BLUE, RUST, SOFT

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.subplots_adjust(left=.058, right=.98, bottom=.122, top=.829, wspace=.29, hspace=.46)
    spectral, gradient, heat, error, profile, speed = axes.flat
    names = ("주파수 대역별 오차", "손실 항별 기울기 크기", "국소 PDE 잔차   ·   7초",
             "시간에 따른 두께장 오차", "중앙 단면   ·   7초", "가중치 갱신 1회당 비용")
    for letter, ax, title in zip("ABCDEF", axes.flat, names):
        ax.set_title(f"{letter}    {title}", loc="left", weight="bold", size=13, pad=12)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.tick_params(labelsize=9)
        if ax is not heat:
            ax.grid(axis="x" if ax is speed else "y", lw=.65, color="#DCE6EC")
            ax.set_axisbelow(True)
    fig.text(.054,.938,f"액막 예측의 여섯 가지 진단   ·   {ACTIVATIONS[activation]}", weight="bold", size=18)
    fig.text(.054,.888,"관측점 10%   ·   시드 17   ·   5,000회 갱신   ·   A–C는 데이터와 물리 손실을 함께 사용한 PINN의 결과입니다.", color=SOFT)
    for i, (color, label) in enumerate(zip((BLUE,"#8A5E9F",RUST), ("k < 4","4 ≤ k < 10","k ≥ 10"))):
        spectral.plot(grad["step"], bands[:, i]*100, color=color, marker="o", ms=3.8, label=label)
    spectral.set(xlabel="갱신 횟수", ylabel="대역별 상대 L₂ 오차 (%)")
    spectral.set_ylim(bottom=0)
    spectral.legend(fontsize=8, loc="lower left", framealpha=.82, edgecolor="none")
    for term,color in zip(TERMS, (BLUE,"#268456","#8A5E9F",RUST)):
        gradient.semilogy(grad["step"], grad["grad_"+term], color=color, marker="o", ms=3.8, label=term.upper())
    gradient.set(xlabel="갱신 횟수", ylabel="기울기 L₂ 노름 (로그)")
    low, high = gradient.get_ylim()
    gradient.set_ylim(bottom=low / (high / low)**.19)
    gradient.legend(loc="lower center", ncol=4, fontsize=8, columnspacing=.8, handlelength=1.1, edgecolor="none")
    image=heat.imshow(abs(resid), origin="lower", extent=(0,20,0,20), cmap="magma", interpolation="none")
    heat.contour(x,x,wet.astype(float), levels=[.5], colors=["#63FFE4"], linewidths=1.1)
    heat.set(xlabel="x (cm)", ylabel="y (cm)", xticks=[0,5,10,15,20], yticks=[0,5,10,15,20])
    bar=fig.colorbar(image,ax=heat, pad=.04)
    bar.set_label("|r| (무차원)")
    bar.ax.tick_params(labelsize=9)
    if seconds[-1]>7:
        error.axvspan(7,seconds[-1],color="#FDE8DB",lw=0)
        error.axvline(7,ls="--",lw=1,c=RUST)
    for values, color, name in zip(errors,(RUST, BLUE),("PINN","MLP")):
        error.plot(seconds,100*values, color=color, label=name, lw=1.9)
    error.set(xlim=(0,seconds[-1]), xlabel="시간 (초)", ylabel="상대 L₂ 오차 (%)")
    error.legend(fontsize=9, frameon=False)
    for values, color, name in zip(profiles, (INK,BLUE,RUST),("FVM","MLP","PINN")):
        profile.plot(x, values, color=color, label=name, lw=1.9)
    profile.set(xlim=(0,20), xlabel="x (cm)", ylabel="두께 (mm)")
    profile.legend(fontsize=9, frameon=False, loc="upper right")
    vals = speed.barh([2,1,0],cost,height=.54,color=[BLUE, SOFT, RUST])
    speed.set(yticks=[2,1,0], yticklabels=["MLP","+ IC/BC","PINN"],xlim=(0,1.32*max(cost)), xlabel="학습 시간 중앙값 (ms)")
    speed.bar_label(vals,fmt="%.2f",padding=5,size=10)
    fig.text(.055,.034,"A   1–7초에서 1초 간격으로 평가한 공간 주파수 k (주기/영역)     ·     C   청록색 선은 FVM의 0.08 mm 등고선     ·     E   y = 10 cm     ·     F   검증 및 파일 저장 시간 제외",color=SOFT,size=10)
    fig.savefig(output_dir(activation)/"pathologies.png", dpi=155)
    plt.close(fig)


def draw_local(x, resid, err, edge, summary, activation):
    """Test whether the narrow front has both a high error and a high residual."""
    if __package__:
        from .figures import plt, SOFT
    else:
        from figures import plt, SOFT
    fig, axes = plt.subplots(1, 2, figsize=(11.8,5.6))
    fig.subplots_adjust(left=.055, right=.96, top=.74, bottom=.16, wspace=.28)
    fig.text(.05,.914,"7초의 전선 부근에서 두께 오차와 PDE 잔차가 차지하는 비율",size=16,weight="bold")
    fig.text(.05,.85,f"관측점 10%   ·   {ACTIVATIONS[activation]} PINN   ·   시드 17   ·   청록색 선 사이의 전선 띠는 전체 면적의 {edge.mean():.2%}입니다.",color=SOFT)
    for ax, arr, label, key, unit in zip(axes, (err, resid), ("두께 오차","PDE 잔차"),
                                         ("edge_relative_sse","edge_relative_residual_energy"),
                                         ("절대 두께 오차 (mm)","|r| (무차원)")):
        image = ax.imshow(abs(arr), extent=(0,20,0,20), origin="lower", interpolation="none", cmap="magma", vmin=0)
        ax.contour(x, x, edge.astype(float), levels=[.5], colors=["#63FFE4"], linewidths=.75)
        ax.set_title(f"{label}   ·   제곱합의 {summary[key]:.2%}", loc="left", weight="bold", pad=10)
        ax.set(xlabel="x (cm)",ylabel="y (cm)",xticks=[0,5,10,15,20], yticks=[0,5,10,15,20])
        bar=fig.colorbar(image, ax=ax, pad=.04)
        bar.set_label(unit)
    fig.text(.05,.025,"전선 띠는 3 × 3 이웃 셀의 FVM 두께가 기준값 0.08 mm 양쪽에 걸친 영역입니다. 지도는 절댓값을 표시합니다.",color=SOFT,size=10)
    fig.savefig(output_dir(activation)/"pathologies_local.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activation", choices=tuple(ACTIVATIONS), default=DEFAULT_ACTIVATION,
                        help=f"Default: {ACTIVATIONS[DEFAULT_ACTIVATION]}.")
    parser.add_argument("--include-future", action="store_true")
    parser.add_argument("--residual", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.residual:
        residual_map(options.activation)
    else:
        diagnostics(options.include_future, options.activation)
