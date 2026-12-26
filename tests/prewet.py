"""Compare a compact cap and a smooth release with and without a base film.

All heights, distances, times and derivatives are dimensionless. Relative L2
uses excess thickness. The Gaussian pair has the same excess volume and shape.
Only the compact cap has a dry exterior. The no-film Gaussian retains tiny
positive tails, so it is not an exact wet/dry interface.
"""

# AI use: OpenAI Codex assisted with this sensitivity study.
from verify import gc, np, relative_l2, restrict


def flat_rhs_rms(h):
    """RMS of the discrete horizontal-bed spatial operator at t=0.

    This is not a PDE residual. In the compact cap h ~ distance**(1/3) just
    inside the edge. Thus Laplacian(h**4) ~ distance**(-2/3) and is not L2
    near the edge. The positive, periodic Gaussian avoids this singularity.
    """
    n = h.shape[0]
    _, b = gc.coefficients(angle=0, nu=2000)
    h4 = h**4
    lap = (np.roll(h4, 1, axis=0) + np.roll(h4, -1, axis=0)
           + np.roll(h4, 1, axis=1) + np.roll(h4, -1, axis=1) - 4*h4) * n**2
    return np.sqrt(np.mean((0.25*b*lap)**2))


def run_case(n, shape):
    if shape != "tail":
        return gc.solve(n=n, shape=shape)
    x, y = gc.centers(n)
    dx = np.sin(np.pi*(x-0.30))/np.pi
    dy = np.sin(np.pi*(y-0.50))/np.pi
    h = 0.90 * np.exp(-2*(dx*dx+dy*dy)/0.135**2)
    assert h.min() > 0
    np.testing.assert_allclose(h + 0.1, gc.initial(n=n, shape="prewet"), atol=1e-15)
    return gc.solve(n=n, shape="custom", custom=h)


def main():
    print("Incline 24 deg, nu=2000 mm^2/s, R=0.135. Metrics use scaled variables.")
    print("The last column uses the horizontal operator at t=0.")
    print("IC          n    rel.L2(t=1)    max|D_x h|(t=1)    min(h)   RMS(flat RHS)")
    for shape, base in (("cap", 0.0), ("tail", 0.0), ("prewet", 0.1)):
        reference = run_case(256, shape)
        excess = reference["frames"][-1] - base
        for n in (64, 96, 128, 256):
            run = reference if n == 256 else run_case(n, shape)
            start, end = run["frames"][0], run["frames"][-1]
            error = "reference" if n == 256 else f"{relative_l2(end-base, restrict(excess, n)):.5%}"
            slope = n * np.max(np.abs(np.roll(end, -1, axis=1) - end))
            rms = flat_rhs_rms(start)
            print(f"{shape:8s} {n:4d}    {error:>10s}       {slope:12.5f}    "
                  f"{run['min']:8.2e}      {rms:9.5f}")
            assert run["min"] >= base - 1e-13 and run["drift"] < 1e-11


if __name__ == "__main__":
    main()
