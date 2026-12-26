# PDE Playground

**MECH0790, Homework 1** • Viscous gravity currents on a horizontal or inclined plane

브라우저에서 얇은 액막이 중력에 의해 퍼지는 과정을 계산한다. 한국어와 영어를 전환할 수 있다. 계산에는 인터넷이나 서버가 필요하지 않다.

## Run the viewer

Open [docs/index.html](docs/index.html) in a modern browser. All plot and solver code is local. The standalone file executes the numerical kernel in the page. A static HTTP host runs it in a Web Worker. For a local server, run `python -m http.server 8000 --bind 127.0.0.1 --directory docs` and open [the local viewer](http://127.0.0.1:8000/).

1. **Incline / 경사면** compares a cap released on a 24° plane with the same release on a flat bed. The downslope direction is positive x.
2. **Flat bed / 수평면** compares the FVM solution to a shifted-time Huppert similarity profile. Try the difference and profile views.
3. **Prewetted bed / 얇은 바탕막** compares a compact dry-bed cap against a smooth mound on 0.4 mm of liquid. Their shapes and volumes differ.
4. **Base film effect / 바탕막 효과** keeps the initial excess shape identical and adds a uniform 0.4 mm base to the second mound. Tiny positive Gaussian tails remain in the first case. Compare the slopes in the profile view.
5. **Two caps / 두 액막** releases two circular caps. **Low viscosity / 낮은 점성** increases the tilt and reduces viscosity.
6. Set the slope, viscosity, initial radius and mesh size or draw an initial film. The overlay at 0.08 mm approximates the front. It does not locate an exact contact line, and no such contour is expected across a uniform 0.4 mm base. Arrows give the direction of depth-averaged flow. The 3D height scale is exaggerated.

## Physics and numerics

For dimensional thickness d, coordinates X, Y in the plane and time s, the volume flux is
`q = K d³ (sin θ eₓ − cos θ ∇d)`, with `K = g′/(3ν)`. Volume conservation gives `∂ₛd + ∇·q = 0`. We assume a thin Newtonian film, negligible inertia and surface tension, no slip at the bed, zero surface shear and hydrostatic pressure. The model omits contact-line microphysics.

Divide lengths by L = 0.20 m, thickness by H = 0.004 m and time by T = 10 s. Write the scaled thickness as h. With g′ = 9.81 m/s², θ in radians for trigonometric functions and ν in m²/s,

```text
h_t + A ∂x(h³) = (B/4) Δ(h⁴)
A = K H² T sin θ / L             B = K H³ T cos θ / L²
```

The UI accepts degrees and mm²/s. Both directions are periodic on the unit square. Shapes that reach an edge reappear at the opposite edge. The 41 recorded times span t = 0 to 1. Arrays are row-major starting at y = 0, x varying fastest. The default cap is centered at (0.30, 0.50) with R = 0.135. For the matched mound experiments, the scaled thickness is `b + 0.9 exp(−2r²/R²)`, where `b = 0` or `0.1` and `r² = [sin²(π(x−0.30)) + sin²(π(y−0.50))]/π²`.

The browser and NumPy solvers reconstruct upwind face values with minmod-limited MUSCL for A ≥ 0. The diffusion term uses centered face differences of h⁴. Forward Euler uses `Δt ≤ 0.8 / (4.5 A n max(h)² + 4 B n² max(h)³)` and lands exactly at each output time. All-zero states advance to the next sample directly. Spatial reconstruction is second order on smooth monotone segments and can drop to first order near extrema. Time stepping is first order. The solver checks for negative thickness without clipping it.

## Reproduce the checks

Use Python 3.9+ with NumPy and Node.js 18+ on PATH. These commands run from the repository root.

```sh
python -m pip install -r requirements.txt
node tests/solver.cjs
python tests/verify.py
python tests/prewet.py
```

- [physics/gravity_current.py](physics/gravity_current.py) implements NumPy FVM and the independent flat similarity formula. [docs/solver.js](docs/solver.js) is the JavaScript kernel. Both use the same numerical scheme.
- [tests/verify.py](tests/verify.py) compares all 41 snapshots between implementations, then checks [the saved benchmark](docs/benchmark.js). Run with `--write` to refresh the benchmark after reviewing any changed results.
- The flat release has `h = τ^(−1/4) [1 − r² τ^(−1/4)/R²]₊^(1/3)`, `τ = 1 + 16Bt/(3R²)`, with Euclidean r from the center. Cell-center samples are compared before the support reaches any periodic image. The reference does not test downhill transport.
- On the slope, use the 256² Python solution projected by cell overlap. These differences measure grid sensitivity. Shared discretization errors can remain. The displayed A−B map uses the total thickness. The wet-bed study compares excess thickness after subtracting the corresponding uniform base.
- The live volume check uses the maximum relative drift over the 41 frames. The history for a sampled analytic solution can vary with sampling at the moving edge. Figures in the verification section use fixed parameters, independent of the controls.

| Grid | Flat exact relative L₂ | 24° vs 256² | Maximum inclined volume drift |
|---|---:|---:|---:|
| 64² | 4.02% | 4.08% | 2.00e−15 |
| 96² | 2.42% | 2.52% | 2.00e−15 |
| 128² | 2.04% | 1.37% | 3.22e−15 |

The dry contact line has a singular slope. At the 96² resolution, the matched smooth mound has a 2.27% excess-height grid gap without a base and 2.05% with the 0.4 mm base. These results do not establish gradient convergence or predict PINN accuracy.

## Data and future work

Download a run as `pde-playground/film-v1` JSON. Preserve its `cfg`, `units` and `times_s` entries. Replace `frames` with a 41 by n² array of scaled model predictions and change the `solver` name. In the viewer, choose **Load prediction file** with the same settings. The viewer requires matching grids and sample times. Use a local file up to 32 MB. No trained model is included in HW1.

The semester will use the same viewer with new solution sources. Future studies may add shallow water with tracer advection–diffusion and 1D/2D isothermal Euler, each with its own verification cases. The release here focuses on the gravity current.

## Repository and publication

The initial release uses the `hw1` branch and the local tag `hw1-v1.0.0`. The `main` branch is the deployable snapshot. Use later homework branches for additional work. The static site root is `docs/`. Keep reports, names, student identifiers, data and the AI transcript outside the public files. For a later approved deployment, select `main` and `/docs` as the Pages source, then insert the verified site and repository URLs in the private report.

## Sources and disclosure

- [J. R. Lister, JFM 242 (1992), 631–653](https://doi.org/10.1017/S0022112092002520) describes inclined viscous gravity currents.
- [H. E. Huppert, JFM 121 (1982), 43–58](https://doi.org/10.1017/S0022112082001797) gives horizontal viscous gravity-current similarity solutions.

OpenAI Codex assisted with literature review, implementation, testing, documentation and translation.
