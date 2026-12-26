"""Conservative finite-volume solver for a viscous gravity current.

Use lengths L in-plane and H normal to the bed, and time T. On the periodic
unit square the scaled height satisfies h_t + A (h^3)_x = (B/4) Laplacian(h^4).
Arrays have shape (ny, nx) with y increasing along the first axis. All solver
arguments use the same units and defaults as the browser.
"""

# AI use: OpenAI Codex assisted with this implementation and its verification.
# J. R. Lister, JFM (1992), https://doi.org/10.1017/S0022112092002520
# H. E. Huppert, JFM (1982), https://doi.org/10.1017/S0022112082001797

import math

import numpy as np

L, H, T, G = 0.2, 0.004, 10.0, 9.81  # m, m, s, m/s^2


def coefficients(angle=24, nu=2000):
    """Convert inclination in degrees and kinematic viscosity in mm²/s."""
    if not 0 <= angle <= 45 or not (math.isfinite(nu) and nu > 0):
        raise ValueError("Invalid slope or viscosity")
    theta = angle * math.pi / 180
    viscosity = nu * 1e-6
    a = G * H**2 * T * math.sin(theta) / (3 * viscosity * L)
    b = G * H**3 * T * math.cos(theta) / (3 * viscosity * L**2)
    return a, b


def centers(n):
    """Coordinate arrays for broadcasting on the cell-centered mesh."""
    axis = (np.arange(n, dtype=float) + 0.5) / n
    return axis[None, :], axis[:, None]


def exact(n=96, nu=2000, radius=0.135, t=1.0):
    """Flat-bed cap with a shifted time origin, before periodic copies meet."""
    x, y = centers(n)
    _, b = coefficients(0, nu)
    tau = 3 * radius**2 / (16 * b)
    a = (1 + t / tau)**(-0.25)
    r2 = (x - 0.30)**2 + (y - 0.50)**2
    return a * np.cbrt(np.maximum(0, 1 - r2 * a / radius**2))


def resample(custom, n):
    """Conservatively project square brush cell averages onto the solver grid."""
    values = np.asarray(custom, dtype=float)
    m = math.isqrt(values.size)
    if not isinstance(n, int) or n < 1:
        raise ValueError("Expected positive target grid size")
    if not m or m*m != values.size or np.any(values < 0) or not np.isfinite(values).all():
        raise ValueError("Expected a square grid of finite nonnegative thicknesses")
    values = values.reshape(m, m)
    if n == m:
        return values.copy()  # solve() updates the resulting array in place.
    # Each target spans m intervals on the common lattice of m*n intervals.
    # Use separability of the two-dimensional overlap weights.
    dst = np.arange(n)[:, None] * m
    src = np.arange(m)[None, :] * n
    overlap = np.minimum(dst + m, src + n) - np.maximum(dst, src)
    weights = np.maximum(overlap, 0) / m
    return weights @ values @ weights.T


def initial(n=96, radius=0.135, shape="cap", custom=None):
    """Presets use cell-center samples. Drawings use projected cell averages."""
    if not isinstance(n, int) or n < 4 or not (math.isfinite(radius) and radius > 0):
        raise ValueError("Invalid grid size or radius")
    if shape == "cap":
        return exact(n=n, radius=radius, t=0.0)
    if shape == "custom":
        return resample(custom, n)
    x, y = centers(n)
    if shape == "gaussian":
        return np.exp(-2 * ((x - 0.30)**2 + (y - 0.50)**2) / radius**2)
    if shape in ("prewet", "tail"):
        dx = np.sin(np.pi * (x - 0.30)) / np.pi
        dy = np.sin(np.pi * (y - 0.50)) / np.pi
        return (0.10 if shape == "prewet" else 0.0) + 0.90 * np.exp(-2 * (dx*dx + dy*dy) / radius**2)
    if shape == "twin":
        def cap(y0):
            return np.cbrt(np.maximum(0, 1 - ((x - 0.27)**2 + (y - y0)**2) / radius**2))
        return cap(0.30) + cap(0.70)
    raise ValueError("Unknown shape")


def solve(n=96, angle=24, nu=2000, radius=0.135, shape="cap", custom=None):
    """Return 41 thickness fields, physical coefficients and conservation data.

    Minmod limits the ratio of adjacent upwind face jumps to the corresponding
    cell jump to [0.5, 1.5]. The flux derivative is bounded by 3 A max(h)^2.
    Each diffusive face contributes at most B n² max(h)^3 to the loss rate.
    The chosen explicit step keeps the update a convex combination of cell
    values. There is no height clipping, mass correction or artificial film.
    """
    a, b = coefficients(angle, nu)
    h = initial(n, radius, shape, custom)
    frames = np.empty((41, n, n), dtype=float)
    frames[0] = h
    mass0 = h.mean()
    low = h.min()
    t = drift = 0.0
    steps = 0
    for k in range(1, 41):
        target = k / 40
        while t < target - 1e-14:
            peak = h.max()
            rate = 4.5 * a * n * peak**2 + 4 * b * n*n * peak**3
            dt = min(target - t, 0.8 / rate) if rate > 0 else target - t

            # Positive downslope velocity selects the left state at each face.
            backward = h - np.roll(h, 1, axis=1)
            forward = np.roll(h, -1, axis=1) - h
            slope = np.maximum(0, np.minimum(backward, forward))
            slope += np.minimum(0, np.maximum(backward, forward))
            face = h + 0.5 * slope
            adv = a * n * face * face * face
            dif = 0.25 * b * n*n * h * h * h * h
            rhs = (np.roll(adv, 1, axis=1) - adv
                   + np.roll(dif, 1, axis=1) + np.roll(dif, -1, axis=1)
                   + np.roll(dif, 1, axis=0) + np.roll(dif, -1, axis=0)
                   - 4 * dif)
            h += dt * rhs
            step_min = h.min()
            if not np.isfinite(step_min) or step_min < 0:
                raise ArithmeticError(f"Invalid thickness at t={t + dt}")
            low = min(low, step_min)
            steps += 1
            t += dt
        frames[k] = h
        if mass0 > 0:
            drift = max(drift, abs(h.mean() / mass0 - 1))
    return dict(n=n, frames=frames, steps=steps, A=a, B=b, drift=drift, min=low)
