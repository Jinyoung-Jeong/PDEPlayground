# PDE Playground

## HW2 · Neural solvers for a viscous gravity current

**[Open the HW2 viewer · HW2 실험 열기](https://jinyoung-jeong.github.io/PDEPlayground/#hw2)** · [Comparison videos](https://jinyoung-jeong.github.io/PDEPlayground/?video=models#hw2) · [Training and evaluation](hw2/README.md)

Compare the finite-volume solution with MLP surface fitting, PDE + IC + BC, and Data + PDE + IC + BC. Select the data budget, seed and training step. The viewer shows the spatial error and relative L₂ error over time. The 7 s line marks the end of training. The interval from 7.05 to 10 s tests temporal extrapolation.

- [Model comparison](https://jinyoung-jeong.github.io/PDEPlayground/?video=models#hw2) and [residual comparison](https://jinyoung-jeong.github.io/PDEPlayground/?video=residuals#hw2) show seed 17 after 30,000 updates. Each network predicts the thickness at each coordinate directly.
- [PDE loss weights](https://jinyoung-jeong.github.io/PDEPlayground/weights.html) compares strong and integral residuals at 10% observations. [Adaptive weighting](https://jinyoung-jeong.github.io/PDEPlayground/integral.html) compares fixed weights, adaptive weights and local mass balance.
- To work offline, open `docs/hw2.html` in a modern browser. All 60 fits and the two videos are included. Full training checkpoints and private coursework are excluded.

OpenAI Codex assisted with implementation, checks, figures, videos and writing.

## HW1 · Viscous gravity current

**MECH0790, Homework 1** • Viscous gravity currents on a horizontal or inclined plane

브라우저에서 얇은 액막이 중력에 의해 퍼지는 과정을 계산한다. 한국어와 영어를 전환할 수 있다. 계산에는 인터넷이나 서버가 필요하지 않다. 수평면에서는 같은 두께 기준으로 반경을 검산하고, 경사면에서는 전선의 위치를 시간에 따라 추적한다. 바탕막 효과는 같은 봉우리의 초과 두께로 비교한다.

**[Open the live viewer · 웹 실험 열기](https://jinyoung-jeong.github.io/PDEPlayground/)**

## Run the viewer

The HW1 viewer starts at 10 s. Press Play to restart from release. The A/B relative L₂ gap uses the norm of B as the denominator. When B is an imported prediction, the relative error uses the norm of the FVM reference A instead. The HW1 signed difference map always shows A − B. The flat check always compares a circular release at 10 s with its exact solution. Open **More** beside the presets or the plot tabs for extra experiments and views. On phones, switch between A and B or use Profile to see both curves together.


Open [docs/index.html](docs/index.html) in a modern browser. All plot and solver code is local. The standalone file executes the numerical kernel in the page. A static HTTP host runs it in a Web Worker. For a local server, run `python -m http.server 8000 --bind 127.0.0.1 --directory docs` and open [the local viewer](http://127.0.0.1:8000/).

1. **Incline / 경사면** compares a cap released on a 24° plane with the same release on a flat bed. The downslope direction is positive x.
2. **Flat bed / 수평면** compares the FVM solution to a shifted-time Huppert similarity profile. Try the difference and profile views.
3. **Prewetted bed / 얇은 바탕막** compares a compact dry-bed cap against a smooth mound on 0.4 mm of liquid. Their shapes and volumes differ.
4. **Base film effect / 바탕막 효과** adds a uniform 0.4 mm base to the second of two identical mounds. Tiny positive Gaussian tails remain in the first case. The default excess-thickness gap is zero at release. Toggle total thickness to see the initial 60.53% gap at 96² due to the film itself. Flux directions and downloaded fields always use total thickness.
5. **Two caps / 두 액막** releases two circular caps. **Steep · low viscosity / 급경사 · 낮은 점성** changes both the tilt to 40° and the kinematic viscosity to 1,000 mm²/s. To isolate viscosity, keep the angle fixed in the parameter comparison.
6. Set the slope, viscosity, initial radius and mesh size or draw an initial film. For a Gaussian, R is a width scale. The overlay is an interpolated 0.08 mm contour. The reported tip uses the rightmost qualifying cell face. It does not locate an exact contact line, and no such contour is expected across a uniform 0.4 mm base. Arrows give the direction of depth-averaged flow. The 3D height scale is exaggerated.

## Physics and numerics

For dimensional thickness d, coordinates X, Y in the plane and time s, the volume flux is
`q = K d³ (sin θ eₓ − cos θ ∇d)`, with `K = g′/(3ν)`. Volume conservation gives `∂ₛd + ∇·q = 0`. We assume a thin Newtonian film, negligible inertia and surface tension, no slip at the bed, zero surface shear and hydrostatic pressure. The model omits contact-line microphysics.

Divide lengths by L = 0.20 m, thickness by H = 0.004 m and time by T = 10 s. Write the scaled thickness as h. With g′ = 9.81 m/s², θ in radians for trigonometric functions and ν in m²/s,

```text
h_t + A ∂x(h³) = (B/4) Δ(h⁴)
A = K H² T sin θ / L             B = K H³ T cos θ / L²
```

The UI accepts degrees and mm²/s. Both directions are periodic on the unit square. Shapes that reach an edge reappear at the opposite edge. The 41 recorded times span t = 0 to 1. Arrays are row-major starting at y = 0, x varying fastest. The default cap is centered at (0.30, 0.50) with R = 0.135. For the matched mound experiments, the scaled thickness is `b + 0.9 exp(−2r²/R²)`, where `b = 0` or `0.1` and `r² = [sin²(π(x−0.30)) + sin²(π(y−0.50))]/π²`.

The advective characteristic speed is 3Ah², so thicker fluid can catch up with the thin leading edge. The diffusivity Bh³ vanishes at the dry edge. At fixed L and H the ratio A/B = (L/H) tan θ varies with tilt. Doubling ν halves both coefficients and doubles the time needed to reach a given state at fixed initial conditions.

The browser and NumPy solvers reconstruct upwind face values with minmod-limited MUSCL for A ≥ 0. The diffusion term uses centered face differences of h⁴. Forward Euler uses `Δt ≤ 0.8 / (4.5 A n max(h)² + 4 B n² max(h)³)` and lands exactly at each output time. All-zero states advance to the next sample directly. Spatial reconstruction is second order on smooth monotone segments and can drop to first order near extrema. Time stepping is first order. The solver checks for negative thickness without clipping it.

The drawing tool stores 128² cell averages. Both solvers weight the source cells by their overlap with each destination cell. An isolated disk two source cells in radius and 4 mm thick retains its 0.1171875 mL volume on 64², 96² and 128² grids, including when it straddles the periodic seam.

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
- The transport checks use one wet cell on the last column of a 4 × 4 periodic mesh. After one step the downstream-minus-upstream thickness is 0 for a flat bed and 0.053201 at 24°. For a separate 96² test the front reaches 11.875 cm both at 5 s with ν = 2,000 mm²/s and at 10 s with twice this viscosity.
- The flat release has `h = τ^(−1/4) [1 − r² τ^(−1/4)/R²]₊^(1/3)`, `τ = 1 + 16Bt/(3R²)`, with Euclidean r from the center. Cell-center samples are compared before the support reaches any periodic image. The reference does not test downhill transport.
- On the slope, use the 256² Python solution projected by cell overlap. These differences measure grid sensitivity. Shared discretization errors can remain. The A−B map follows the selected total or excess basis. The fixed wet-bed table always compares excess thickness with each case's own 256² excess field.
- The live volume check uses the maximum relative drift over the 41 frames. The history for a sampled analytic solution can vary with sampling at the moving edge. Figures in the verification section use fixed parameters, independent of the controls.

| Grid | Flat exact relative L₂ | 24° vs 256² | Maximum inclined volume drift |
|---|---:|---:|---:|
| 64² | 4.02% | 4.08% | 2.00e−15 |
| 96² | 2.42% | 2.52% | 2.00e−15 |
| 128² | 2.04% | 1.37% | 3.22e−15 |

The dry contact line has a singular slope. At the 96² resolution, the matched smooth mound has a 2.27% excess-height grid gap without a base and 2.05% with the 0.4 mm base. These results do not establish gradient convergence or predict PINN accuracy.

### Where is the front?

The circular release uses a threshold c = 0.08 mm / H = 0.02. For the horizontal test the numerical radius is √(area/π) over cells with h ≥ c. At the same threshold the exact radius is `L R τ^(1/8) √(1 − c³ τ^(3/4))`. Using c = 0 in that formula gives the support radius. Both cell sampling and discretization contribute to the measured gap. The exact continuum volume stays at 3πR²L²H/4, or 6.87066 mL. Sampling the moving edge on 96² cells makes the estimated volume vary by up to 0.513% from the initial sample.

The rightmost front on the incline is the right face of the last cell above or at the threshold. Tracking stops when the detected front reaches the periodic x seam. In the default 96² run its x coordinates at 0, 5 and 10 s are 8.75, 11.875 and 13.542 cm. The position changes in whole cell increments. Its distance from the finer result can increase even when the thickness field improves.

| Grid | Flat equivalent radius at 10 s | Radius gap | 24° rightmost x at 10 s |
|---|---:|---:|---:|
| 64² | 3.6219 cm | 2.43% | 13.4375 cm |
| 96² | 3.5960 cm | 1.70% | 13.5417 cm |
| 128² | 3.5787 cm | 1.21% | 13.4375 cm |
| Reference | 3.5360 cm (analytic) | — | 13.3594 cm (256²) |

## Data and future work

Download a run as `pde-playground/film-v1` JSON. Preserve its `cfg`, `units` and `times_s` entries. Replace `frames` with a 41 by n² array of scaled model predictions and change the `solver` name. In the viewer, choose **Load prediction file** with the same settings. The viewer requires matching grids and sample times. Use a local file up to 32 MB. No trained model is included in HW1.

The semester will use the same viewer with new solution sources. Future studies may add shallow water with tracer advection–diffusion and 1D/2D isothermal Euler, each with its own verification cases. The release here focuses on the gravity current.

## Repository and publication

GitHub Pages serves the static site from /docs on main. The hw1 branch and tag hw1-v1.2.0 mark the submission version. Reports, student information, and the private conversation log stay outside the published files.

## Sources and disclosure

- [J. R. Lister, JFM 242 (1992), 631–653](https://doi.org/10.1017/S0022112092002520) describes inclined viscous gravity currents.
- [H. E. Huppert, JFM 121 (1982), 43–58](https://doi.org/10.1017/S0022112082001797) gives horizontal viscous gravity-current similarity solutions.

OpenAI Codex assisted with literature review, implementation, testing, documentation and translation.
