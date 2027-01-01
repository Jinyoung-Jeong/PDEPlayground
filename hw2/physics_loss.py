"""HW2 residuals and their smoke tests. Requires PyTorch, no training.

field accepts (N,3) dimensionless x,y,t and returns (N,1) signed h.
Any affine input transform belongs inside field, before the first layer.
The network must evaluate rows independently for the batched derivatives.
"""
# AI use: OpenAI Codex assisted with the formulas, implementation and tests.
import math

import torch

if __package__:
    from .design import CFG, gc
else:
    from design import CFG, gc


A, B = gc.coefficients(CFG["angle"], CFG["nu"])
R = CFG["radius"]
Q_SCALE = A + B / R
T_SCALE = R / Q_SCALE
T_END = 0.7  # 7 s, independent of the snapshot frequency
BOX = (4 / CFG["n"], 4 / CFG["n"], 1 / 40)  # full widths


def training_sites(generator, device="cpu", dtype=torch.float32):
    """Draw physics sites from a separate RNG. No FVM observations are read."""
    opts = dict(generator=generator, device=device, dtype=dtype)
    xyz = torch.rand(504, 3, **opts)
    xyz[:, 2] = (1 - xyz[:, 2]) * T_END
    sides = torch.rand(32, 2, **opts)
    sides[:, 1] *= T_END
    n = CFG["n"]
    k = torch.randint(n * n, (256,), generator=generator, device=device)
    x, y = (k % n + 0.5).to(dtype) / n, (k // n + 0.5).to(dtype) / n
    ic = torch.stack((x, y, torch.zeros_like(x)), dim=1)
    h0 = (1 - ((x - 0.30)**2 + (y - 0.50)**2) / R**2).clamp_min(0).pow(1 / 3)
    box_seeds = torch.rand(21, 3, **opts)
    return xyz, sides, ic, h0[:, None], box_seeds


def derivative(value, xyz):
    if not value.requires_grad:  # constant field or derivative
        return torch.zeros_like(xyz)
    gradient = torch.autograd.grad(value.sum(), xyz, create_graph=True, allow_unused=True)[0]
    return torch.zeros_like(xyz) if gradient is None else gradient


def flux(field, xyz, a=A, b=B):
    h = field(xyz)
    if h.shape != (len(xyz), 1):
        raise ValueError("Expected one column of thickness per coordinate")
    d = derivative(h**4, xyz)
    return h, a * h**3 - (b / 4) * d[:, :1], -(b / 4) * d[:, 1:2]


def strong(field, xyz, a=A, b=B):
    """Unweighted, unscaled divergence of (qx, qy, h)."""
    xyz = xyz.detach().requires_grad_(True)
    h = field(xyz)
    if h.shape != (len(xyz), 1):
        raise ValueError("Expected one column of thickness per coordinate")
    # Expand div(A h³ e_x - B h³ grad h) to reuse the same first derivatives
    # in both flux components and the time derivative.
    hx, hy, ht = derivative(h, xyz).split(1, dim=1)
    lap = derivative(hx, xyz)[:, :1] + derivative(hy, xyz)[:, 1:2]
    return ht + h.square() * (3 * a * hx - b * (3 * (hx.square() + hy.square()) + h * lap))


def periodic_loss(field, sides):
    """sides has rows (tangential position, dimensionless time) in [0,1]×[0,0.7]."""
    u, t = sides.split(1, dim=1)
    lo, hi = torch.zeros_like(u), torch.ones_like(u)
    faces = [(lo, u, t), (hi, u, t), (u, lo, t), (u, hi, t)]
    xyz = torch.cat([torch.cat(face, dim=1) for face in faces]).detach().requires_grad_(True)
    h, qx, qy = flux(field, xyz)
    # Compare Cartesian components at opposite faces, not outward fluxes.
    left, right, bottom, top = h.chunk(4)
    qleft, qright, _, _ = qx.chunk(4)
    _, _, qbottom, qtop = qy.chunk(4)
    mismatches = (left - right, bottom - top, (qleft - qright) / Q_SCALE,
                  (qbottom - qtop) / Q_SCALE)
    return torch.cat(mismatches).square().mean()


def box_residual(field, unit_centers, widths=BOX, a=A, b=B):
    """Alternative to strong(). Sample centers via U[0,1]^3, keeping boxes inside.

    Integrate the two spatial fluxes and the time-face thickness with a
    two-node Gauss rule in each tangential direction. Divide by box volume.
    """
    extent = unit_centers.new_tensor((1.0, 1.0, T_END))
    width = unit_centers.new_tensor(widths)
    if not ((width > 0) & (width <= extent)).all():
        raise ValueError("The control volume must fit in the training domain")
    if not ((unit_centers >= 0) & (unit_centers <= 1)).all():
        raise ValueError("Provide normalized samples in the unit cube")
    center = width / 2 + unit_centers * (extent - width)
    signs = center.new_tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    offsets = []
    for axis in range(3):
        block = center.new_zeros((2, 4, 3))
        block[:, :, axis] = center.new_tensor([-1.0, 1.0])[:, None]
        block[:, :, [j for j in range(3) if j != axis]] = signs / math.sqrt(3)
        offsets.append(block)
    offset = torch.stack(offsets).reshape(24, 3) * width / 2
    xyz = (center[:, None, :] + offset).reshape(-1, 3).detach().requires_grad_(True)
    h, qx, qy = flux(field, xyz, a, b)
    terms = []
    for axis, values in enumerate((qx, qy, h)):
        face = values.reshape(len(center), 3, 2, 4)[:, axis].mean(dim=-1)
        terms.append((face[:, 1] - face[:, 0]) / width[axis])
    return sum(terms)[:, None]


def physics_terms(field, generator, device, dtype, residual):
    """Return separate scalar mean squares, including nondimensional scales.

    Use a dedicated generator on the field device. The same sample sequence
    is drawn in every condition, even when the interior residual is omitted.
    """
    if residual not in ("none", "strong", "box"):
        raise ValueError(f"Unknown residual: {residual}")
    xyz, sides, ic, h0, boxes = training_sites(generator, device, dtype)
    initial = field(ic)
    if initial.shape != h0.shape:
        raise ValueError("Expected one column of thickness per coordinate")
    terms = {"ic": (initial - h0).square().mean(), "bc": periodic_loss(field, sides)}
    if residual != "none":
        r = strong(field, xyz) if residual == "strong" else box_residual(field, boxes)
        terms["pde"] = (T_SCALE * r).square().mean()
    return terms


def check():
    rng = torch.Generator().manual_seed(17)
    sites, sides, ic, h0, boxes = training_sites(rng, dtype=torch.float64)
    assert sites[:, 2].max() <= T_END and sides[:, 1].max() <= T_END
    assert ic[:, 2].abs().max() == 0 and boxes.shape == (21, 3)
    ij = (ic[:, :2] * CFG["n"]).long()
    ic_ref = torch.from_numpy(gc.initial(CFG["n"], radius=R, shape="cap"))
    torch.testing.assert_close(h0[:, 0], ic_ref[ij[:, 1], ij[:, 0]], rtol=1e-11, atol=1e-12)
    unit = torch.rand(21, 3, generator=rng, dtype=torch.float64)
    extent = unit.new_tensor([1, 1, T_END])
    xyz = unit * extent
    constant = lambda z: torch.full_like(z[:, :1], 0.4)
    assert strong(constant, xyz).abs().max() < 1e-13
    assert box_residual(constant, unit).abs().max() < 1e-13
    assert periodic_loss(constant, xyz[:, 1:]).item() < 1e-13

    # The exact flat solution is smooth strictly inside the moving cap.
    _, b0 = gc.coefficients(0, CFG["nu"])
    def flat(z):
        factor = (1 + 16 * b0 * z[:, 2:] / (3 * R**2))**(-0.25)
        r2 = (z[:, :1] - 0.30)**2 + (z[:, 1:2] - 0.50)**2
        return factor * (1 - factor * r2 / R**2)**(1 / 3)

    interior = xyz.clone()
    interior[:, :2] = xyz.new_tensor([0.30, 0.50]) + (xyz[:, :2] - 0.5) * R
    flat_error = strong(flat, interior, 0, b0).abs().max().item()
    assert flat_error < 1e-11

    # Verify advection, diffusion and time signs against an independent expression.
    slope = xyz.new_tensor([0.17, -0.13, 0.09])
    affine = lambda z: 0.2 + (z * slope).sum(dim=1, keepdim=True)
    coeff = 3 * (A * slope[0] - B * slope[:2].square().sum())
    expected = slope[2] + coeff * affine(xyz).square()
    torch.testing.assert_close(strong(affine, xyz), expected, rtol=1e-11, atol=1e-12)
    assert periodic_loss(affine, xyz[:, 1:]) > 0
    width = xyz.new_tensor(BOX)
    centers = width / 2 + unit * (extent - width)
    variance = (width * slope).square().sum() / 12
    average = slope[2] + coeff * (affine(centers).square() + variance)
    box_error = (box_residual(affine, unit) - average).abs().max().item()
    assert box_error < 1e-11
    print(f"PASS constant, periodic, flat interior ({flat_error:.2e}), affine, box ({box_error:.2e})")

    # Check the expanded residual and its parameter gradient against the
    # conservative expression on a nonlinear field, without optimizing it.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        net = torch.nn.Sequential(torch.nn.Linear(3, 12), torch.nn.Tanh(),
                                  torch.nn.Linear(12, 12), torch.nn.Tanh(),
                                  torch.nn.Linear(12, 1)).double()
    def field(z):
        return net(2 * z / extent - 1)

    z = sites[:30].clone().requires_grad_(True)
    h, qx, qy = flux(field, z)
    divergence = (derivative(h, z)[:, 2:] + derivative(qx, z)[:, :1]
                  + derivative(qy, z)[:, 1:2])
    expanded = strong(field, z)
    torch.testing.assert_close(divergence, expanded, rtol=1e-11, atol=1e-12)
    grads = [torch.autograd.grad(v.square().mean(), tuple(net.parameters()))
             for v in (divergence, expanded)]
    torch.testing.assert_close(grads[0], grads[1], rtol=1e-10, atol=1e-12)

    for mode in ("none", "strong", "box"):
        net.zero_grad(set_to_none=True)
        terms = physics_terms(field, rng.manual_seed(17), "cpu", torch.float64, mode)
        assert set(terms) == ({"ic", "bc"} if mode == "none" else {"ic", "bc", "pde"})
        torch.testing.assert_close(terms["ic"], (field(ic) - h0).square().mean())
        torch.testing.assert_close(terms["bc"], periodic_loss(field, sides))
        if mode != "none":
            r = strong(field, sites) if mode == "strong" else box_residual(field, boxes)
            torch.testing.assert_close(terms["pde"], T_SCALE**2 * r.square().mean())
        sum(terms.values()).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    print("PASS divergence, parameter gradients, paired IC/BC, scaled loss and backward in all modes")


if __name__ == "__main__":
    check()
