"""Paired CPU timing for the 10% strong, adaptive and integral study.
Run python -B hw2/integral_cost.py to measure and plot, or add --plot for plot only.
Use --repeat to save a separate replication without replacing the original measurements.
The measured Adam steps have zero learning rate and cannot modify the checkpoints.
AI use: OpenAI Codex assisted with implementation and analysis.
"""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import design as d

OUT = d.OUT / "study30" / "integral"
WARMUP, REPEATS = 12, 72
FULL = ("data", "conditions", "hybrid", "adaptive_base", "adaptive_refresh", "box")
ISOLATED = ("values", "strong_pde", "box_pde")


def write(prefix, stem, rows):
    with (OUT / f"{prefix}_{stem}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def workload():
    progress = {}
    for f in (OUT / "runs").glob("box_*/history.csv"):
        with f.open(encoding="utf-8-sig") as log:
            rows = list(csv.DictReader(log))
        complete = [int(r["step"]) for r in rows if r.get("step", "").isdigit()]
        progress[f.parent.name] = max(complete, default=0)
    return dict(utc=datetime.now(timezone.utc).isoformat(), integral_history_steps=progress)


def orders(modes, rng):
    """Randomize block by block, balancing how often each mode is timed first or last."""
    n = len(modes)
    assert WARMUP % n == REPEATS % n == 0
    for _ in range((WARMUP + REPEATS) // n):
        base = rng.permutation(modes)
        for k in rng.permutation(n):
            yield np.roll(base, k).tolist()


def benchmark(prefix):
    import torch
    from train import Field, tensors
    from physics_loss import training_sites, physics_terms, strong, box_residual, T_SCALE

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    with np.load(d.OUT / "reference.npz") as z:
        data = dict(z)
    manifest = json.loads((OUT.parent / "manifest.json").read_text(encoding="utf-8"))
    paths = {(it["group"], it["seed"]): Path(it["path"]) for it in manifest if it["percent"] == 10}
    start_state = workload()
    rng = np.random.default_rng(10429)
    trials, medians = [], []
    for seed in d.SEEDS:
        base = paths["hybrid", seed]
        cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
        assert cfg["labels"] == 5600 and cfg["updates"] == 30000 and cfg["batch_size"] == 256
        assert cfg["activation"] == "tanh" and cfg["optimizer"] == "Adam"
        net = Field("tanh")
        frozen = torch.load(base / "model_30000.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(frozen)
        (x, y), _ = tensors(data, cfg, "cpu")
        params = list(net.parameters())
        opts = {k: torch.optim.Adam(params, lr=0.) for k in FULL}
        # Use weights from the actual Adaptive history for the timed weighted loss.
        with (paths["improved", seed] / "history.csv").open(encoding="utf-8-sig") as f:
            logs = list(csv.DictReader(f))
        assert [int(r["step"]) for r in logs] == list(range(100, 30001, 100))
        weights = [{k: float(r["lambda_" + k]) for k in ("data","ic","bc","pde")} for r in logs]
        assert all(abs(sum(w.values()) - 4.) < 1e-9 for w in weights)

        def step(mode, i, w):
            """Replicate timed training kernels, omitting validation, logs and model I/O."""
            batches = torch.Generator().manual_seed(807000 + i)
            sites = torch.Generator().manual_seed(117000 + i)
            opt = opts[mode]
            adaptive = mode in ("adaptive_base", "adaptive_refresh")
            start = perf_counter_ns()
            opt.zero_grad(set_to_none=True)
            ids = torch.randint(len(x), (256,), generator=batches, device="cpu")
            terms = {"data": (net(x[ids]) - y[ids]).square().mean()}
            if mode != "data":
                residual = {"conditions": "none", "box": "box"}.get(mode, "strong")
                terms.update(physics_terms(net, sites, "cpu", torch.float32, residual))
            loss = sum(w[k]*v for k,v in terms.items()) if adaptive else sum(terms.values())
            if mode == "adaptive_refresh":
                grads = {}
                for k, v in terms.items():
                    parts = torch.autograd.grad(v, params, retain_graph=True, allow_unused=True)
                    grads[k] = sum(p.square().sum().item() for p in parts if p is not None)**.5
            loss.backward()
            opt.step()
            t_step = perf_counter_ns()
            # train.py updates lambdas after its elapsed_s timer. Also record inclusive cost.
            if mode == "adaptive_refresh":
                inv = {k: 1./(grads[k]+1.e-12) for k in w}
                total = sum(inv.values())
                new = {k: .9*w[k]+.1*(.25+3*inv[k]/total) for k in w}
                overhead = (perf_counter_ns() - t_step)/1.e6
                assert abs(sum(new.values()) - 4.) < 1.e-9
            else:
                overhead = 0.
            return (t_step-start)/1.e6, overhead, [v.item() for v in terms.values()]

        def isolated(mode, points, boxes):
            """Compare just the PDE forward and backward to 504 ordinary model outputs."""
            start = perf_counter_ns()
            net.zero_grad(set_to_none=True)
            if mode == "strong_pde":
                r = T_SCALE * strong(net, points)
            elif mode == "box_pde":
                r = T_SCALE * box_residual(net, boxes)
            else:
                r = net(points)
            value = r.square().mean()
            value.backward()
            return (perf_counter_ns()-start)/1.e6, value.item()

        seed_rows = []
        for i, (order, iso) in enumerate(zip(orders(FULL,rng), orders(ISOLATED,rng)), -WARMUP):
            w = weights[int(i*len(logs)/REPEATS)]
            ms, terms = {}, {}
            for key in order:
                t, overhead, terms[key] = step(key, i, w)
                ms[key + "_ms"] = t
                if key == "adaptive_refresh":
                    ms["lambda_ms"] = overhead
            # Confirm the common labels, physics samples and residual computations per trial.
            assert all(terms[k][0] == terms["data"][0] for k in FULL)
            assert all(terms[k][:3] == terms["conditions"] for k in FULL if k != "data")
            assert terms["hybrid"] == terms["adaptive_refresh"] == terms["adaptive_base"]
            points, _, _, _, boxes = training_sites(torch.Generator().manual_seed(117000+i))
            assert len(points) == 24 * len(boxes) == 504
            for key in iso:
                ms[key + "_ms"], value = isolated(key, points, boxes)
                if key != "values":
                    assert value == terms["hybrid" if key == "strong_pde" else "box"][-1]
            if i < 0:
                continue
            ms["improved_timer_ms"] = .99*ms["adaptive_base_ms"] + .01*ms["adaptive_refresh_ms"]
            ms["improved_ms"] = ms["improved_timer_ms"] + .01*ms["lambda_ms"]
            for key in ("hybrid","improved","data"):
                ms["box_vs_"+key] = ms["box_ms"]/ms[key+"_ms"]
            ms["box_vs_strong_pde"] = ms["box_pde_ms"]/ms["strong_pde_ms"]
            ms["saving_pct"] = 100*(1.-ms["box_vs_hybrid"])
            ms["adaptive_refresh_extra_ms"] = ms["adaptive_refresh_ms"] - ms["adaptive_base_ms"]
            ms["strong_extra_ms"] = ms["hybrid_ms"] - ms["conditions_ms"]
            ms["box_extra_ms"] = ms["box_ms"] - ms["conditions_ms"]
            assert np.isfinite(list(ms.values())).all()
            seed_rows.append(dict(seed=seed,trial=i+1,order=" ".join(order),iso_order=" ".join(iso),
                                  **dict(sorted(ms.items()))))
        assert all(torch.equal(frozen[k], v) for k, v in net.state_dict().items())
        assert len(seed_rows) == REPEATS
        for mode in FULL:
            for pos in range(len(FULL)):
                assert sum(r["order"].split()[pos] == mode for r in seed_rows) == REPEATS//len(FULL)
        med = {k: float(np.median([r[k] for r in seed_rows])) for k in ms}
        medians.append(dict(seed=seed,**dict(sorted(med.items()))))
        trials.extend(seed_rows)
        print(seed, {k: round(med[k],4) for k in ("hybrid_ms","improved_ms","box_ms","saving_pct")},flush=True)

    end_state = workload()
    write(prefix,"trials",trials)
    write(prefix,"seed",medians)
    summary=[]
    for k in medians[0]:
        if k=="seed": continue
        a = [s[k] for s in medians]
        summary.append(dict(metric=k, mean=np.mean(a), sd=np.std(a, ddof=1)))
    write(prefix,"summary",summary)
    (OUT / f"{prefix}_metadata.json").write_text(json.dumps(dict(
        platform=platform.platform(), processor=platform.processor(), torch=torch.__version__,
        threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        before=start_state, after=end_state, seeds=list(d.SEEDS), paired_trials_per_seed=REPEATS,
        warmups_per_seed=WARMUP, model="10% Hybrid Tanh [3,128,128,1], final step 30000, FP32, same frozen weights per seed",
        included="Sampling data and physics, zero_grad, forward, losses, backward, Adam.step(lr=0).",
        excluded="Disk, validation, logging, diagnostic-only gradients, scheduling, RNG construction.",
        adaptive="Weights replayed from logged Adaptive history. Paired estimate 99% normal plus 1% refresh including norm evaluation and coefficient update. improved_timer_ms excludes the scalar coefficient update as in the trainer.",
        pairing="Same observed and condition sites in each pair. Strong 504 points. Integral 21 boxes by 24 face nodes. Balanced random rotation within blocks.",
        isolated="PDE only, including box geometry for box_pde, excluding sampling, data, conditions and Adam. values is a 504-output forward/backward control.",
        summary="Mean and sample SD of three seed medians. Differences and ratios calculated within each trial before median.",
        limitations="Shared CPU, timing is hardware and workload dependent. Benchmark does not measure convergence or end-to-end elapsed time.",
        ai_use="OpenAI Codex assisted with implementation and analysis."
    ),indent=2),encoding="utf-8")


def plot(prefix):
    from figures import plt, INK, SOFT
    from matplotlib.ticker import MaxNLocator
    with (OUT/f"{prefix}_summary.csv").open(encoding="utf-8-sig") as f:
        s={r["metric"]:(float(r["mean"]),float(r["sd"])) for r in csv.DictReader(f)}
    fig,axs=plt.subplots(1,2,figsize=(12.3,4.45))
    fig.subplots_adjust(left=.118,right=.938,wspace=.44,top=.69,bottom=.23)
    fig.text(.032,.891,"같은 가중치에서 비교한 학습 비용",size=17,weight="bold",color=INK)
    fig.text(.032,.802,"CPU 1스레드  ·  Adam 학습률 0  ·  지점 평가 504회  ·  시드별 72회 중앙값의 평균 ± 표본 표준편차",color=SOFT,size=10)
    for i,(names, labels, colors, title) in enumerate([
        (["hybrid_ms","improved_ms","box_ms"],["Hybrid","Adaptive","Integral"],
        ["#176c9c","#89549e","#087d71"],"표본 추출부터 Adam 갱신까지"),
        (["values_ms","strong_pde_ms","box_pde_ms"],["출력값 대조","강형 잔차","적분 잔차"],
        ["#879daa","#176c9c","#087d71"],"잔차 계산과 역전파만 측정")]):
        ax=axs[i]
        y=np.arange(3)
        m,sd=np.array([s[n] for n in names]).T
        xmax=max(m+sd)
        ax.barh(y, m, height=.51, color=colors, xerr=sd,
                error_kw=dict(ecolor=INK,capsize=3,lw=1))
        for j in y:
            ax.text(m[j]+sd[j]+.025*xmax,j,f"{m[j]:.2f}",va="center",size=11,weight="bold")
        ax.set_yticks(y,labels)
        ax.set(xlim=(0,1.21*xmax),ylim=(2.55,-.55),xlabel="시간 (ms)")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.set_title(title,loc="left",size=12,weight="bold",pad=8)
        ax.tick_params(length=0,pad=6)
        ax.grid(axis="x",color="#dae5ec",lw=.75)
        ax.set_axisbelow(True)
        ax.spines[["top","right","left"]].set_visible(False)
    fig.text(.031,.032,"Adaptive는 일반 단계 99회와 계수 조절 1회의 가중평균으로 추정했다. 검증·파일 저장 시간은 제외했다.",size=9,color=SOFT)
    fig.text(.975,.032,"분석 지원  ·  OpenAI Codex",ha="right",size=8.5,color=SOFT)
    fig.savefig(OUT/f"{prefix}.png",facecolor="white",dpi=134)
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plot",action="store_true",help="Regenerate the plot from saved medians.")
    ap.add_argument("--repeat",action="store_true",help="Save a separate measurement under cost_repeat*.")
    opt=ap.parse_args()
    prefix="cost_repeat" if opt.repeat else "cost"
    OUT.mkdir(parents=True,exist_ok=True)
    if opt.plot:
        plot(prefix)
    else:
        benchmark(prefix)
        # Separate torch and pyplot to avoid loading two OpenMP runtimes on Windows.
        subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--plot",
                        *(["--repeat"] if opt.repeat else [])],check=True)
