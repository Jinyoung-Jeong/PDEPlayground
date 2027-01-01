"""Independent reference, loss and sampling tests used by audit30.py."""
# AI use: OpenAI Codex assisted with these reproducibility checks.
import math

import numpy as np
import torch

if __package__:
    from . import design as d, physics_loss as p, train
else:
    import design as d
    import physics_loss as p
    import train


N, R, L, H, T, NU = 96, .135, .2, .004, 10., .002
SEEDS, BUDGETS = (17, 29, 43), (1, 3, 10, 30, 100)
X = (np.arange(N) + .5) / N
K = np.arange(1, 141)
THETA = math.radians(24)
A = 9.81 * H**2 * T / (3 * NU * L) * math.sin(THETA)
B0 = 9.81 * H**3 * T / (3 * NU * L**2)
B = B0 * math.cos(THETA)
Q = A + B / R
TAU = R / Q


def reference(data):
    """Solve 4,000 steps in original units of scaled time, without HW1 blocking."""
    meta = dict(n=N, angle=24, nu=2000, radius=R, shape="cap", L=L, H=H, T=T,
                frame_rate=20, obs_per_frame=400, threshold=.02, steps=4000,
                axis=X, t=np.arange(201) / 200, times_s=np.arange(201) / 20,
                ic_frame=0, train_frames=K, future_frames=np.arange(141, 201),
                viewer_frames=np.arange(0, 201, 5), seeds=SEEDS, percentages=BUDGETS,
                query_frames=np.setdiff1d(K[4::5], [5, 35, 70, 105, 140]))
    for key, val in meta.items():
        np.testing.assert_array_equal(data[key], val, err_msg=key)
    np.testing.assert_allclose([data["A"], data["B"], p.A, p.B, p.R, p.Q_SCALE,
                                p.T_SCALE, p.T_END], [A, B, A, B, R, Q, TAU, .7], rtol=1e-14)
    ref = data["frames"]
    assert ref.dtype == np.float64 and ref.shape == (201, N, N) and ref.min() >= 0
    drift = np.max(np.abs(ref.sum((1, 2)) / ref[0].sum() - 1))
    assert drift < 1e-11 and abs(drift - data["drift"]) < 1e-14
    rebuilt = d.solve_reference()
    assert rebuilt["steps"] == 4000
    stored_error = np.max(np.abs(ref - rebuilt["frames"]))
    assert stored_error < 1e-12
    # The independent reconstruction uses a single physical viscosity and
    # face flux differences even for diffusion. x is the fastest axis.
    dt = .0025 / T
    h = np.cbrt(np.maximum(0, 1 - ((X[None, :]-.30)**2 + (X[:, None]-.50)**2) / R**2))
    cfl_bound = dt * (4.5*A*N*h.max()**2 + 4*B*N*N*h.max()**3)
    assert cfl_bound < .8
    err = np.max(np.abs(h - ref[0]))
    for k in range(1, 201):
        for _ in range(20):
            lo, hi = h - np.roll(h, 1, 1), np.roll(h, -1, 1) - h
            slope = .5 * (np.sign(lo) + np.sign(hi)) * np.minimum(abs(lo), abs(hi))
            h4 = h**4
            qx = A * (h + .5*slope)**3 - B*N/4 * (np.roll(h4, -1, 1) - h4)
            qy = -B*N/4 * (np.roll(h4, -1, 0) - h4)
            h -= dt*N * ((qx - np.roll(qx, 1, 1)) + (qy - np.roll(qy, 1, 0)))
        err = max(err, np.max(abs(h - ref[k])))
    assert err < 1e-12
    hw1 = d.gc.solve(n=N, angle=24, nu=2000, radius=R, shape="cap")
    def l2(f):
        return np.sqrt((f**2).sum(axis=(1, 2)))
    gap = np.max(l2(hw1["frames"] - ref[::5]) / l2(ref[::5]))
    assert gap < .01
    return dict(A=A, B=B, q_scale=Q, t_scale=TAU, cfl_bound=cfl_bound,
                drift=drift, hw1_steps=hw1["steps"], hw1_max_gap_pct=100*gap,
                stored_max_abs=stored_error, independent_max_abs=err)


def splits(data):
    """Regenerate full saved permutations before testing the actual supervised tensors."""
    rng = np.random.default_rng(2027)
    val, test, pool = np.split(np.stack([rng.permutation(N*N) for _ in K]), [1000, 2000], 1)
    np.testing.assert_array_equal(val, data["val_idx"])
    np.testing.assert_array_equal(test, data["interp_idx"])
    def tensor_check(batch, ids):
        k = np.repeat(K, ids.shape[1])
        j, i = np.divmod(ids.ravel(), N)
        xyz = np.column_stack((X[i], X[j], k/200)).astype(np.float32)
        np.testing.assert_array_equal(batch[0].numpy(), xyz)
        np.testing.assert_array_equal(batch[1].numpy(), data["frames"][k, j, i, None].astype(np.float32))
    for s, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        order = np.stack([rng.permutation(row)[:1680] for row in pool])
        np.testing.assert_array_equal(order, data["train_order"][s])
        union = np.column_stack((val, test, order))
        assert np.all(np.diff(np.sort(union, axis=1), axis=1) > 0)
        for pct in (0, *BUDGETS):
            cfg = dict(percent=pct, labels=560*pct, observed_frames=140 if pct else 0, seed=seed)
            batch, validation = train.tensors(data, cfg, "cpu")
            tensor_check(validation, val)
            if pct:
                tensor_check(batch, order[:, :4*pct])
            else:
                assert batch is None
        xyz, sides, ic, _, boxes = p.training_sites(torch.Generator().manual_seed(seed+20000))
        assert xyz.shape == (504, 3) and sides.shape == (32, 2) and ic.shape == (256, 3)
        assert ((xyz[:, 2] > 0) & (xyz[:, 2] <= .7)).all() and sides[:, 1].max() <= .7
        assert ic[:, 2].abs().max() == 0 and 0 <= boxes.min() <= boxes.max() <= 1
        width = p.BOX[2]
        low = boxes[:, 2] * (.7 - width)
        assert low.min() >= 0 and (low + width).max() <= .7


def physics(data):
    """Manufactured smooth fields and an FD test through both Tanh layers."""
    def generator():
        return torch.Generator().manual_seed(20017)
    z, sides, ic, h0, boxes = p.training_sites(generator(), dtype=torch.float64)
    i, j = (ic[:, :2] * N).long().T
    cap_error = (h0[:, 0] - torch.from_numpy(data["frames"][0, j, i])).abs().max().item()
    assert cap_error < 1e-12
    def constant(u):
        return torch.full_like(u[:, :1], .4)
    assert p.strong(constant, z).count_nonzero() == p.periodic_loss(constant, sides) == 0
    assert p.box_residual(constant, boxes).count_nonzero() == 0

    def flat(u):
        x, y, t = u.split(1, 1)
        c = (1 + 16*B0*t/(3*R**2))**(-.25)
        return c * (1 - c*((x-.30)**2 + (y-.50)**2)/R**2)**(1/3)
    interior = z.clone()
    interior[:, :2] = torch.tensor([.30, .50]) + (z[:, :2] - .5)*R
    flat_res = p.strong(flat, interior, a=0, b=B0).abs().max().item()
    assert flat_res < 1e-12

    # A nonperiodic field probes all four terms, including the sign and scale
    # of the flux component along each axis. Use explicit one-sided values.
    ax, ay, at = .35, -.18, .45
    def affine(u):
        x, y, t = u.split(1, 1)
        return .5 + ax*x + ay*y + at*t
    u, time = sides.T
    left, bottom = .5 + ay*u + at*time, .5 + ax*u + at*time
    dx = (A - B*ax) * (left**3 - (left+ax)**3)
    dy = -B*ay * (bottom**3 - (bottom+ay)**3)
    r = at + 3*affine(z)**2 * (A*ax - B*(ax*ax+ay*ay))
    truth = dict(ic=((affine(ic) - h0)**2).mean(),
                 bc=(ax**2 + ay**2 + (dx**2 + dy**2).mean()/Q**2)/4,
                 pde=(r**2).mean()*TAU**2)
    terms = p.physics_terms(affine, generator(), "cpu", torch.float64, "strong")
    assert set(terms) == set(truth)
    loss_diff = max(abs((terms[key] - val).item()) for key, val in truth.items())
    assert loss_diff < 1e-12

    # AD derivatives are taken in (x,y,t) before Field's input transform.
    torch.manual_seed(17)
    field = train.Field("tanh").double().eval()
    points = z[:96]
    z_ad = points.clone().requires_grad_()
    h_ad = field(z_ad)
    grad_ad = p.derivative(h_ad, z_ad)
    residual = p.strong(field, points).detach()
    with torch.no_grad():
        h = field(points)
        torch.testing.assert_close(h, field.net(points*field.scale - 1), atol=0, rtol=0)
        eps = 1e-4
        neighbors = [(field(points+e), field(points-e)) for e in torch.eye(3, dtype=points.dtype)*eps]
        grad = torch.cat([(a-b)/(2*float(eps)) for a, b in neighbors], dim=1)
        lap = sum((a+b-2*h)/eps**2 for a, b in neighbors[:2])
        hx, hy, ht = grad.split(1, 1)
        direct = ht + 3*A*h**2*hx - B*(3*h**2*(hx**2+hy**2) + h**3*lap)
        grad_diff = (grad_ad-grad).abs().max().item()
        res_diff = (residual-direct).abs().max().item()
    assert grad_diff < 1e-7 and res_diff < 1e-7
    return dict(cap_max_abs=cap_error, flat_residual=flat_res, affine_loss_max_abs=loss_diff,
                gradient_fd_max_abs=grad_diff, residual_fd_max_abs=res_diff)
