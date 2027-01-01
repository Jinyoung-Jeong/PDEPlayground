"""Run the read-only numerical and 30,000-update audit from the repository root.

    python -B hw2/audit30.py             # existing results, report missing runs
    python -B hw2/audit30.py --strict    # require every registered run and film

Only artifacts/hw2_005/study30/audit/ is written. Never launches training.
"""
# AI use: OpenAI Codex assisted with the audit and Korean report.
import argparse
import csv
import json
import math
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import torch

if __package__:
    from . import audit30_math as tests, design as d, train, verify
else:
    import audit30_math as tests
    import design as d
    import train
    import verify


BASE = d.OUT / "study30"
OUT = BASE / "audit"
SEEDS, BUDGETS = tests.SEEDS, tests.BUDGETS
STEPS = range(500, 30001, 500)
KEYS = ("data", "ic", "bc", "pde")
MEASURES = ("interp_pct", "future_pct", "freeze_pct", "at10_pct")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    fields = list(dict.fromkeys(key for r in rows for key in r))
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def manifest():
    items = read(BASE / "manifest.json")
    planned = [(g, p) for g in ("mlp", "hybrid") for p in BUDGETS]
    planned.extend([("physics", 0), ("conditions", 10)])
    if any(r["group"] == "improved" for r in items):
        planned.append(("improved", 10))
    assert len(items) == len(set(r["path"] for r in items)) == 3*len(planned)
    assert {(r["group"], r["percent"], r["seed"]) for r in items} == {
        (g, p, s) for g, p in planned for s in SEEDS}
    return items


def check_config(item, path):
    g, pct, seed = item["group"], item["percent"], item["seed"]
    expected = dict(group=g, seed=seed, percent=pct, labels=560*pct,
                    observed_frames=140 if pct else 0, stage="main", updates=30000,
                    ic_bc=int(g != "mlp"), activation="tanh",
                    residual="strong" if g in ("hybrid", "physics", "improved") else "none")
    if g == "improved":
        expected.update(method="inverse_gradient_norm", weight_ema=.9, weight_period=100,
                        weight_floor=.25, weight_eps=1e-12)
    assert path.name == train.tag(expected)
    cfg, result = read(path / "config.json"), read(path / "result.json")
    for key, value in expected.items():
        assert cfg[key] == result[key] == value, (key, cfg[key], result[key], value)
    assert not cfg.get("omit") and not result.get("omit")
    for key, value in dict(device="cpu", threads=1, optimizer="Adam", scheduler="cosine",
                           start_lr=.001, end_lr=.0001, batch_size=256, train_end_s=7,
                           hidden=[128, 128]).items():
        assert cfg[key] == value, (key, cfg[key])
    return cfg, result


def history(path, cfg, result):
    adaptive = cfg["group"] == "improved"
    active = {"mlp": {"data"}, "conditions": {"data", "ic", "bc"},
              "physics": {"ic", "bc", "pde"}, "hybrid": set(KEYS),
              "improved": set(KEYS)}[cfg["group"]]
    weights = np.ones(4)
    rows = table(path / "history.csv")
    start = 0 if cfg["group"] == "mlp" else 100
    assert [int(row["step"]) for row in rows] == list(range(start, 30001, 100))
    assert float(rows[-1]["val"]) == result["val"] and float(rows[-1]["elapsed_s"]) == result["elapsed_s"]
    assert all(np.isfinite(float(r["val"])) and float(r["val"]) >= 0 for r in rows)
    assert np.all(np.diff([float(r["elapsed_s"]) for r in rows]) > 0)
    vals = []
    for r in rows:
        k = int(r["step"])
        if not k:
            continue
        vals.append(float(r["val"]))
        assert math.isclose(float(r["lr"]), .00055+.00045*math.cos(math.pi*(k-1)/29999), rel_tol=1e-12)
        assert {key for key in KEYS if r[key]} == active
        has_grad = k in STEPS or adaptive
        assert {key for key in KEYS if r["grad_"+key]} == (active if has_grad else set())
        terms = [float(r[key]) for key in KEYS if key in active]
        assert all(math.isfinite(x) and x >= 0 for x in terms)
        total = np.dot(weights, terms) if adaptive else sum(terms)
        assert math.isclose(total, float(r["loss"]), rel_tol=3e-7)
        if has_grad:
            norms = [float(r["grad_"+key]) for key in KEYS if key in active]
            assert all(math.isfinite(x) and x > 0 for x in norms)
        if adaptive:
            np.testing.assert_allclose([float(r["lambda_"+k]) for k in KEYS], weights, rtol=1e-10)
            inv = 1 / (np.array(norms) + 1e-12)
            weights = .9*weights + .1*(.25 + 3*inv/inv.sum())
    best = np.minimum.accumulate(vals)
    plateau = next((100*(i+1) for i in range(19, 300) if best[i] > .99*best[i-10]), None)
    target = next((100*(i+1) for i in range(2, 300) if max(vals[i-2:i+1]) <= .1), None)
    assert result["plateau_step"] == plateau and result["target_step"] == target
    return {int(r["step"]): r for r in rows}


def weights(path, k):
    return torch.load(path / f"model_{k:04}.pt", weights_only=True, map_location="cpu")


@torch.no_grad()
def infer(state, xyz):
    values = []
    for batch in xyz.split(8192):
        z = batch * state["scale"] - 1
        for i in [0, 2, 4]:
            z = torch.nn.functional.linear(z, state[f"net.{i}.weight"], state[f"net.{i}.bias"])
            if i < 4:
                z = torch.tanh(z)
        values.append(z[:, 0])
    return torch.cat(values)


def check_log_point(state, row, trainset, val):
    for name, batch in [("val", val), ("train_rel_l2", trainset)]:
        if name not in row:
            continue
        x, y = batch
        pred = infer(state, x)
        if "val_mse" not in row:
            score = torch.linalg.vector_norm(pred - y[:, 0]) / torch.linalg.vector_norm(y)
        else:
            err = (pred.double() - y[:, 0].double()).square()
            score = (err.sum()/y[:, 0].double().square().sum()).sqrt()
            mse = "val_mse" if name == "val" else "train_mse"
            np.testing.assert_allclose(err.mean().item(), float(row[mse]), rtol=1e-5)
        np.testing.assert_allclose(score.item(), float(row[name]), rtol=1e-5)


def check_files(item, cfg, path, data, pred, logs):
    """All weight tensors and file counts, sampled film content and weight-to-log replay."""
    seed = cfg["seed"]
    torch.manual_seed(seed)
    net = train.Field("tanh")
    assert sum(p.numel() for p in net.parameters()) == 17153
    initial = net.state_dict()
    assert torch.equal(initial["scale"], torch.tensor([2., 2., 2./.7]))
    training, val = train.tensors(data, cfg, "cpu")
    if (path / "model_0000.pt").is_file():
        torch.testing.assert_close(initial, weights(path, 0), atol=0, rtol=0)
        if 0 in logs:
            check_log_point(initial, logs[0], training, val)
        init = "saved"
    else:
        # The early matched runs checked the seed against the Part A state
        # before training. That is a weaker record than their own saved state.
        assert item["source"] == "review"
        anchor = d.OUT / "part_a_30k" / "tanh" / "runs" / f"mlp_p10_t140_s{seed}"
        torch.testing.assert_close(initial, weights(anchor, 0), atol=0, rtol=0)
        init = "reconstructed_vs_anchor"
    for k in STEPS:
        state = weights(path, k)
        assert set(state) == set(initial) and torch.equal(state["scale"], initial["scale"])
        assert all(t.shape == initial[name].shape and t.dtype == torch.float32
                   and torch.isfinite(t).all() for name, t in state.items())
        if k in (500, 30000):
            check_log_point(state, logs[k], training, val)
    verify.check_checkpoint(path, 30000, cfg, pred)
    films = Path(item["films"])
    available = [k for k in STEPS if (films / f"step_{k:04}.json").is_file()]
    for k in available:
        assert 0 < (films / f"step_{k:04}.json").stat().st_size <= 32_000_000
    if 500 in available:
        film = read(films / "step_0500.json")
        assert film["step"] == 500 and film["seed"] == seed and film["labels"] == cfg["labels"]
        assert film["solver"] == train.NAMES[cfg["group"]] and film["activation"] == "tanh"
        assert film["format"] == "pde-playground/film-v1" and film["times_s"] == list(np.arange(41)/4)
        values = np.array(film["frames"])
        assert values.shape == (41, 9216) and np.isfinite(values).all()
        rng = np.random.default_rng(seed)
        frames = np.repeat(np.arange(41), 32)
        ids = rng.integers(9216, size=len(frames))
        j, i = np.divmod(ids, 96)
        points = np.column_stack((tests.X[i], tests.X[j], frames/40))
        point_pred = infer(weights(path, 500), torch.tensor(points, dtype=torch.float32))
        np.testing.assert_allclose(values[frames, ids], point_pred.numpy(), atol=3e-6, rtol=1e-5)
    if films != path:
        if 30000 in available:
            assert (films/"step_30000.json").read_bytes() == (path/"step_30000.json").read_bytes()
        if (films/"provenance.json").is_file():
            records = read(films/"provenance.json")
            assert [r["step"] for r in records] == list(STEPS)
            for r in records:
                k = r["step"]
                assert r["file"] == f"step_{k:04}.json" and r["checkpoint"] == f"model_{k:04}.pt"
                assert r["origin"] == ("original" if (path / r["file"]).exists() else "restored_posthoc")
        else:
            return init, len(available), False
    return init, len(available), len(available) == 60


def metrics(data, pred, cfg, result):
    ref = data["frames"]
    scores = {}
    def compare(name, y, h):
        # Millimetres are used only for the two regional RMSEs.
        error2 = (y-h)**2
        wet = h >= .02
        scores[name+"_pct"] = 100 * np.sqrt(error2.sum() / (h*h).sum())
        scores[name+"_wet_mm"] = 4 * np.sqrt(error2[wet].mean())
        scores[name+"_thin_mm"] = 4 * np.sqrt(error2[~wet].mean())
        scores[name+"_negative_share_pct"] = 100 * error2[y < 0].sum() / error2.sum()
    kk = tests.K[:, None]
    def select(idx):
        return (kk, *np.divmod(idx, 96))
    pts = select(data["interp_idx"])
    compare("interp", pred[pts], ref[pts])
    compare("future", pred[141:], ref[141:])
    compare("freeze", np.broadcast_to(pred[140], ref[141:].shape), ref[141:])
    for key in ("interp", "future"):
        np.testing.assert_allclose(scores[key+"_pct"], 100*result[key], rtol=1e-12)
    for key, k in [("ic_pct", 0), ("at7_pct", 140), ("at10_pct", 200)]:
        scores[key] = 100*verify.relative(pred[k], ref[k])
    v = select(data["val_idx"])
    scores["val_pct"] = 100*verify.relative(pred[v], ref[v])
    if cfg["labels"]:
        subset = data["train_order"][SEEDS.index(cfg["seed"]), :, :4*cfg["percent"]]
        obs = select(subset)
        scores["train_pct"] = 100*verify.relative(pred[obs], ref[obs])
        if cfg["group"] == "mlp":
            np.testing.assert_allclose(scores["train_pct"], 100*result["train_rel_l2"], rtol=1e-5)
            for name, key in [("train_mse", obs), ("val_mse", v)]:
                np.testing.assert_allclose(np.mean((pred[key]-ref[key])**2), result[name], rtol=1e-5)
    return scores


def aggregate(rows):
    means, differences = [], []
    index = {(r["group"], r["percent"], r["seed"]): r for r in rows}
    for g, pct in sorted({(g, pct) for g, pct, seed in index}):
        if not all((g, pct, seed) in index for seed in SEEDS):
            continue
        avg = dict(group=g, percent=pct)
        for key in MEASURES:
            numbers = [index[g, pct, seed][key] for seed in SEEDS]
            avg[key], avg[key+"_sd"] = np.mean(numbers), np.std(numbers, ddof=1)
        means.append(avg)
    pairs = [("mlp", b, "hybrid", b) for b in BUDGETS]
    pairs += [(g, 100, g, 10) for g in ("mlp", "hybrid")]
    pairs += [("mlp", 10, "conditions", 10), ("conditions", 10, "hybrid", 10),
              ("mlp", 10, "physics", 0), ("physics", 0, "hybrid", 10),
              ("hybrid", 10, "improved", 10)]
    for g, pct, other, budget in pairs:
        for seed in SEEDS:
            r = index.get((g, pct, seed))
            s = index.get((other, budget, seed))
            if r and s:
                differences.append(dict(seed=seed, baseline=f"{g}_{pct}", comparison=f"{other}_{budget}",
                                        interp_pp=s["interp_pct"]-r["interp_pct"],
                                        future_pp=s["future_pct"]-r["future_pct"]))
    return means, differences


def check_previous(rows, means):
    """Optional cross-check of the private prior tables, if the earlier study is present."""
    review = d.ROOT.parent / "HW2_review"
    labels = {("mlp", 10): "MLP10", ("mlp", 100): "MLP100", ("hybrid", 10): "Hybrid",
              ("conditions", 10): "ICBC", ("physics", 0): "Physics"}
    count = 0
    for filename, current in [("by_seed_30000.csv", rows), ("summary_30000.csv", means)]:
        if not (review / filename).is_file():
            continue
        old = {(r["case"], int(r.get("seed", 0))): r for r in table(review / filename)}
        for row in current:
            label = labels.get((row["group"], row["percent"]))
            if label:
                source = old[label, row.get("seed", 0)]
                for k in (row.keys() & source.keys()) - {"seed", "val_pct"}:
                    np.testing.assert_allclose(row[k], float(source[k]), rtol=1e-6, atol=1e-10, err_msg=k)
                count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="fail if a fit or film set is pending")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Python -O disables verification assertions")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    with np.load(d.OUT / "reference.npz") as z:
        data = dict(z)
    tests.splits(data)
    checks = {**tests.reference(data), **tests.physics(data)}
    print("PASS FVM, scales, residuals, splits and tensors", flush=True)
    runs, rows = [], []
    items = manifest()
    controls = {r["seed"]: Path(r["path"]) for r in items if r["group"]=="hybrid" and r["percent"]==10}
    checks["adaptive_equal_at_step100"] = []
    for item in items:
        path = Path(item["path"])
        keys = {key: item[key] for key in ("group", "percent", "seed")}
        entry = dict(**item, labels=560*item["percent"], updates=30000, status="pending")
        runs.append(entry)
        if not (path / "result.json").is_file():
            continue
        cfg, result = check_config(item, path)
        logs = history(path, cfg, result)
        if cfg["group"] == "improved" and (controls[cfg["seed"]] / "result.json").is_file():
            # The adaptive rule begins at update 101. This also cross-checks
            # seeded batch and site alignment without replaying optimization.
            first = table(controls[cfg["seed"]] / "history.csv")[0]
            assert int(first["step"]) == 100
            keys100 = (*KEYS, "loss", "val", "lr")
            np.testing.assert_allclose([float(logs[100][k]) for k in keys100],
                                       [float(first[k]) for k in keys100], rtol=1e-6)
            checks["adaptive_equal_at_step100"].append(cfg["seed"])
        with np.load(path / "prediction.npz") as z:
            np.testing.assert_array_equal(z["times_s"], data["times_s"])
            assert z["frames"].dtype == np.float32
            pred = z["frames"].astype(float)
        assert pred.shape == (201, 96, 96) and np.isfinite(pred).all()
        verify.check_scores(path, pred, data, result)
        init, films, ready = check_files(item, cfg, path, data, pred, logs)
        entry.update(status="pass" if ready else "films_pending", init=init, checkpoints=60,
                     films_found=films, torch=cfg["torch"], loss_logs=300,
                     grad_logs=300 if cfg["group"]=="improved" else 60)
        rows.append(dict(**keys, **metrics(data, pred, cfg, result)))
        print("PASS", path.name, "films", films, flush=True)
    means, pairs = aggregate(rows)
    checks["previous_table_rows"] = check_previous(rows, means)
    checks["completed"] = len(rows)
    checks["film_sets"] = sum(r["status"] == "pass" for r in runs)
    save("inventory.csv", runs)
    save("by_seed.csv", rows)
    save("summary.csv", means)
    save("paired.csv", pairs)
    (OUT/"checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    (OUT/"audit.md").write_text(report(checks, runs, means), encoding="utf-8")
    print(f"Verified {len(rows)}/{len(runs)} results and {checks['film_sets']}/{len(runs)} film sets. See {OUT}.")
    if args.strict and checks["film_sets"] != len(runs):
        raise SystemExit("Pending fits or films, see inventory.csv")


def report(c, runs, means):
    n_control = sum(r["group"] == "conditions" and r["status"] != "pending" for r in runs)
    n_improved = sum(r["group"] == "improved" and r["status"] != "pending" for r in runs)
    n_old = sum(r["source"] in ("review", "part_a") and r["status"] != "pending" for r in runs)
    reconstructed = sum(r.get("init") == "reconstructed_vs_anchor" for r in runs)
    lines = "\n".join(
        f'| {m["group"]} | {m["percent"]} | {m["interp_pct"]:.2f} ± {m["interp_pct_sd"]:.2f} '
        f'| {m["future_pct"]:.2f} ± {m["future_pct_sd"]:.2f} | {m["freeze_pct"]:.2f} '
        f'| {m["at10_pct"]:.2f} |' for m in means)
    return f"""# HW2 3만 회 실험 독립 검산

기본 실험 {c['completed']-n_control-n_improved}/33회, IC·BC 대조군 {n_control}/3회, 개선 실험 {n_improved}/{len(runs)-36}회 검산 완료. 기존 {n_old}회와 신규 {c['completed']-n_old}회를 포함한다. 60개 시점의 JSON이 갖춰진 실행은 {c['film_sets']}/{len(runs)}회다. 5천 회 보조 실험은 이 집계에서 제외했다.

저장소 루트에서 `python -B hw2/audit30.py`를 실행하면 학습 없이 현재 완료된 결과를 다시 검사한다. `--strict`를 붙이면 한 실행 또는 JSON 한 개만 빠져도 실패한다. `inventory.csv`에 원본 경로와 상태가 있으므로 로컬에만 보관한다. `checks.json`에 반올림 전 오차가 있다.

## 기준 해와 단위

- 경사각 24°, 동점도 ν = 0.002 m²/s, L = 0.2 m, H = 0.004 m, T = 10 s. 위치·두께·시간은 각각 L, H, T로 나눈다. 96² 셀의 중심을 사용한다. 반경 R = 0.135는 2.7 cm이다.
- A = gH²T sin(24°)/(3νL) = {c['A']:.10f}, B = gH³T cos(24°)/(3νL²) = {c['B']:.10f}. `reference.npz`와 HW1 함수를 사용한 재계산의 최대 절대차는 {c['stored_max_abs']:.2e}다.
- HW2는 0.1초씩 100개 블록으로 나누고 각 블록의 국소 시간에 맞춰 A와 B를 100으로 나눈다. 같은 식을 원래 계수로 직접 적분해 검산했다. 주기 격자에서 minmod 상류면 대류와 h⁴ 차분 확산을 면 유량으로 작성했다. 0.0025초 × 4,000회, 20회마다 0.05초 간격으로 총 201장을 저장한다. 최대 절대차 {c['independent_max_abs']:.2e}, 최대 상대 체적 편차 {c['drift']:.2e}, 안정성 추정 상한 {c['cfl_bound']:.3f} < 0.8이다.
- HW1 기본 적분은 가변 간격 {c['hw1_steps']}회다. 0.25초 간격 공통 41장의 시각별 상대 L₂ 차이는 최대 {c['hw1_max_gap_pct']:.4f}%다. 채점 기준은 HW2 201장이다. 이 검산은 동일 격자의 재현성을 검사하며 연속해에 대한 수렴률을 보장하지 않는다.

## 잔차와 조건

주기 유량은 q = (Ah³ − Bh³hₓ, −Bh³hᵧ)다. 강형 잔차는

`r = hₜ + A∂ₓ(h³) − (B/4)Δ(h⁴) = hₜ + 3Ah²hₓ − B(3h²|∇h|² + h³Δh)`.

1. 초기 두께는 `[1 − ((x−0.30)² + (y−0.50)²)/R²]₊^(1/3)`이다. 해석식과 원본 셀 값 차이는 표본 최대 {c['cap_max_abs']:.2e}다. 상수장의 강형·적분형 잔차와 주기 손실은 0이다.
2. 수평면에서 A = 0, B₀ = B/cos(24°)로 두고 `a = (1+16B₀t/(3R²))^(−1/4)`, `h = a(1−aρ²/R²)^(1/3)`를 대입했다. ρ는 초기 중심과의 거리다. 지지집합 내부에서 최대 |r| = {c['flat_residual']:.2e}다. 전선에서는 고전 미분을 가정하지 않았다.
3. Tanh 입력은 `(2x−1, 2y−1, 2t/0.7−1)`이다. 변환 전 좌표로 미분하면 1차에는 2, 2, 2/0.7이, 공간 2차에는 4가 곱해진다. FP64 모델 96점에서 좌표 간격 10⁻⁴의 중심차분과 비교한 자동미분 오차는 1차 최대 {c['gradient_fd_max_abs']:.2e}, 잔차 최대 {c['residual_fd_max_abs']:.2e}다.
4. Q = A+B/R = {c['q_scale']:.8f}, τ = R/Q = {c['t_scale']:.8f}. 주기 BC는 좌우·상하의 두께 차이와 해당 축 유량 차이/Q의 네 제곱을 평균한다. PDE는 (τr)², IC와 데이터는 각 두께 차이의 제곱을 각각 평균한다. 선형 시험장 `0.5+0.35x−0.18y+0.45t`에서 IC·BC·PDE 손실과 수식의 최대 절대차는 {c['affine_loss_max_abs']:.2e}다.

기본 실험에서 각 평균 앞의 계수는 1이다. R에 걸친 단위 두께 변화를 가정한 유량·시간 척도다. 손실 크기와 기울기가 같아진다는 보장은 없다. 한 갱신에 내부 균등점 504개, 초기 셀 중심 256개, 주기 경계 축별 32쌍을 쓴다. 별도 평균은 표본 수가 가중치로 직접 작용하는 것을 막는다. 공간 전체의 균등 표본은 전선 표본이 적을 수 있다. 강형은 매끄러운 신경망에서 국소 오차를 직접 평가하지만 전선 부근의 2차 미분에 민감하다. 적분형은 일차 미분 유량을 쓰며, 상자 내부의 부호 상쇄와 구적 오차가 생길 수 있다. 기존 보조 실험의 21상자 × 24점은 504회 평가에 맞지만 계산시간까지 같지는 않다.

개선 실험은 100회마다 기록한 항별 기울기로 다음 구간의 가중치를 재계산해 로그와 대조한다. `uᵢ = 1/(||∇Lᵢ||₂ + 10⁻¹²)`, `λᵢ ← 0.9λᵢ + 0.1(0.25 + 3uᵢ/Σu)`, 초기 λᵢ = 1이다. 300건 모두 직전 가중치로 해당 갱신의 손실 합을 검산한다. 가중치를 처음 바꾸기 직전인 100회에 기존 Hybrid 10%와 손실·검증값이 일치한 완료 실험은 {len(c['adaptive_equal_at_step100'])}회다.

## 공정 비교와 파일 검사

- `default_rng(2027)`로 시각별 검증·보간 집합을 다시 만들고 남은 셀 순서를 시드 17·29·43으로 재생성했다. 학습 텐서와 대조해 중복 없음과 포함관계를 확인했다. 0초는 IC 전용, 0.05~7초에 140시각 × 4·12·40·120·400점이다. 100%는 관측 예산 56,000점을 뜻한다. 검증 14만 점과 보간 14만 점은 분리되고, 7.05~10초의 552,960점이 외삽 시험이다.
- 같은 시드에서 Xavier 초기화, 관측 배치에는 시드+10000, 물리점에는 시드+20000을 쓴다. 데이터 배치는 256점 복원 추출이다. Physics only의 관측 배치는 비어 있다. 물리점과 경계는 7초 이내다. 난수 흐름은 코드와 재생성한 표본으로 확인했다. 과거 매 갱신의 표본 원본 기록은 없다.
- FP32 Tanh 3→128→128→1, 선형 출력, 17,153개 매개변수, CPU 단일 스레드, Adam 30,000회, 코사인 학습률 0.001→0.0001을 확인했다. 기존 대조 실험 중 {reconstructed}회는 0회 가중치가 없어 같은 시드의 초기화와 MLP 10% 저장값의 일치를 확인했다. 이 경우 과거 초기 파일을 직접 확인한 것은 아니다.
- 각 실행에서 100회 간격 300건의 활성 손실·합·학습률, 500회 간격 60건의 항별 기울기 기록과 전체 가중치의 형상·유한성을 검사했다. 손실과 기울기는 해당 갱신 전, 검증과 저장 모델은 갱신 후다. 500·30,000회 검증값을 가중치에서 재계산했다. 각 JSON의 존재·크기를 확인하고, 500회(있는 경우)와 30,000회의 실제 값을 표본 추론과 대조했다. 최종 JSON 41장은 201장 원자료 중 해당 시각 전체와 대조했다. 복원본은 `provenance.json`으로 구분한다.

## 30,000회 고정 결과

출력 부호를 유지해 집합 전체에서 `100 × ||예측−FVM||₂ / ||FVM||₂`로 계산했다. 세 시드가 완료된 조건만 평균 ± 표본 표준편차로 표시한다. 마지막 두 열은 각각 자신의 7초 예측을 고정해 60장에 평가한 평균과 10초 한 장의 평균이다.

| 군 | 관측 % | 보간 % | 외삽 % | 7초 고정 % | 10초 % |
|---|---:|---:|---:|---:|---:|
{lines}

`by_seed.csv`에 FVM 0.08 mm 이상·미만 영역별 RMSE(mm)와 음수 예측 지점의 전체 제곱오차 기여율(%)도 남겼다. `paired.csv`는 같은 시드에서 비교군 − 기준군(%p)이며 음수가 개선이다. 최종 원자료로 `result.json`과 201시각의 `diagnostics.csv`를 검산했다. 기존 점검표와 겹치는 시드별·집계 {c['previous_table_rows']}행도 주요 지표를 대조했다.

검산 코드와 이 기록의 작성에 OpenAI Codex를 사용했다.
"""


if __name__ == "__main__":
    main()
