// AI use: OpenAI Codex assisted with this finite-volume solver and its tests.
// J. R. Lister (1992) https://doi.org/10.1017/S0022112092002520
// H. E. Huppert (1982) https://doi.org/10.1017/S0022112082001797
// h_t + A (h^3)_x = (B/4) Laplacian(h^4). Arrays are row-major from y=0 up.
(function () {
  "use strict";
  const scales = {L: 0.2, H: 0.004, T: 10, g: 9.81};
  const defaults = {n: 96, angle: 24, nu: 2000, radius: 0.135, shape: "cap"};

  function coefficients({angle = 24, nu = 2000} = {}) {
    if (!Number.isFinite(angle) || angle < 0 || angle > 45 ||
        !Number.isFinite(nu) || nu <= 0) throw new RangeError("Invalid slope or viscosity");
    const {L, H, T, g} = scales;
    const theta = angle * Math.PI / 180;
    const viscosity = nu * 1e-6; // mm²/s to m²/s
    return {
      A: g * H**2 * T * Math.sin(theta) / (3 * viscosity * L),
      B: g * H**3 * T * Math.cos(theta) / (3 * viscosity * L**2)
    };
  }

  function checkGrid(n, radius) {
    if (!Number.isInteger(n) || n < 4 || !Number.isFinite(radius) || radius <= 0)
      throw new RangeError("Invalid grid size or radius");
  }

  // A finite-volume release with a shifted time origin. The exact reference
  // always uses the horizontal bed and the same physical viscosity.
  function exact({n = 96, nu = 2000, radius = 0.135} = {}, t = 1) {
    checkGrid(n, radius);
    const {B} = coefficients({angle: 0, nu});
    const tau = 3 * radius**2 / (16 * B);
    const a = (1 + t / tau)**(-0.25);
    const h = new Float64Array(n*n);
    for (let j = 0; j < n; j++) {
      const y = (j + 0.5) / n - 0.50;
      for (let i = 0; i < n; i++) {
        const x = (i + 0.5) / n - 0.30;
        const z = 1 - (x*x + y*y) * a / (radius*radius);
        h[j*n + i] = z > 0 ? a * Math.cbrt(z) : 0;
      }
    }
    return h;
  }

  // Painted data are cell-centered as well. Infer the source resolution
  // rather than assuming that the display, brush and solver grids match.
  function resample(custom, n) {
    const m = Math.sqrt(custom?.length);
    if (!Number.isInteger(m) || m < 1) throw new RangeError("Expected a square array");
    for (const value of custom)
      if (!Number.isFinite(value) || value < 0) throw new RangeError("Invalid thickness");
    if (m === n) return new Float64Array(custom);
    const h = new Float64Array(n*n);
    for (let j = 0; j < n; j++) {
      const y = (j + 0.5) * m / n - 0.5, iy = Math.floor(y), fy = y - iy;
      const row0 = ((iy + m) % m) * m, row1 = ((iy + 1) % m) * m;
      for (let i = 0; i < n; i++) {
        const x = (i + 0.5) * m / n - 0.5, ix = Math.floor(x), fx = x - ix;
        const l = (ix + m) % m, r = (ix + 1) % m;
        const lo = (1-fx)*custom[row0+l] + fx*custom[row0+r];
        const hi = (1-fx)*custom[row1+l] + fx*custom[row1+r];
        h[j*n+i] = (1-fy)*lo + fy*hi;
      }
    }
    return h;
  }

  function initial(opts = {}) {
    const {n = 96, radius = 0.135, shape = "cap", custom} = opts;
    checkGrid(n, radius);
    if (shape === "cap") return exact(opts, 0);
    if (shape === "custom") return resample(custom, n);
    if (!["gaussian", "twin", "prewet", "tail"].includes(shape)) throw new RangeError("Unknown shape");
    const cap = r2 => Math.cbrt(Math.max(0, 1 - r2/(radius*radius)));
    const h = new Float64Array(n*n);
    for (let j = 0; j < n; j++) {
      const y = (j + 0.5) / n;
      for (let i = 0; i < n; i++) {
        const x = (i + 0.5) / n;
        if (shape === "prewet" || shape === "tail") {
          const dx = Math.sin(Math.PI*(x-0.30))/Math.PI;
          const dy = Math.sin(Math.PI*(y-0.50))/Math.PI;
          h[j*n+i] = (shape === "prewet" ? .10 : 0) + 0.90*Math.exp(-2*(dx*dx+dy*dy)/(radius*radius));
        } else if (shape === "gaussian") {
          const r2 = (x-0.30)**2 + (y-0.50)**2;
          h[j*n+i] = Math.exp(-2*r2/(radius*radius));
        } else {
          const dx2 = (x-0.27)**2;
          h[j*n+i] = cap(dx2 + (y-0.30)**2) + cap(dx2 + (y-0.70)**2);
        }
      }
    }
    return h;
  }

  function minmod(a, b) {
    if (a > 0 && b > 0) return Math.min(a, b);
    if (a < 0 && b < 0) return Math.max(a, b);
    return 0;
  }

  function solve(opts = {}) {
    const {n = 96} = opts;
    const {A, B} = coefficients(opts);
    let h = initial(opts), next = new Float64Array(n*n);
    const adv = new Float64Array(n*n), dif = new Float64Array(n*n);
    const frames = [h.slice()];
    const mass = field => field.reduce((sum, x) => sum + x, 0) / (n*n);
    const m0 = mass(h);
    let min = Infinity, peak = 0, t = 0, steps = 0, drift = 0;
    for (const v of h) { min = Math.min(min, v); peak = Math.max(peak, v); }

    for (let k = 1; k <= 40; k++) {
      const target = k / 40;
      while (t < target - 1e-14) {
        // Minmod bounds the jump of consecutive upwind face states by
        // 1.5 times the cell jump. The cubic flux has slope <= 3 A peak².
        // The four diffusive neighbors contribute at most 4 B n² peak³.
        const rate = 4.5*A*n*peak**2 + 4*B*n*n*peak**3;
        const dt = rate > 0 ? Math.min(target - t, 0.8/rate) : target - t;
        for (let j = 0; j < n; j++) {
          const row = j*n;
          for (let i = 0; i < n; i++) {
            const c = row+i, l = i ? c-1 : c+n-1, r = i+1<n ? c+1 : row;
            const v = h[c];
            const face = v + 0.5*minmod(v-h[l], h[r]-v);
            adv[c] = A*n*face*face*face;
            dif[c] = 0.25*B*n*n*v*v*v*v;
          }
        }
        peak = 0;
        for (let j = 0; j < n; j++) {
          const row = j*n, down = ((j+n-1)%n)*n, up = ((j+1)%n)*n;
          for (let i = 0; i < n; i++) {
            const c = row+i, l = i ? c-1 : c+n-1, r = i+1<n ? c+1 : row;
            const rhs = adv[l] - adv[c] + dif[l] + dif[r] + dif[down+i] + dif[up+i] - 4*dif[c];
            const v = h[c] + dt*rhs;
            if (!(v >= 0 && Number.isFinite(v))) throw new Error("Invalid thickness after update");
            next[c] = v;
            if (v > peak) peak = v;
            if (v < min) min = v;
          }
        }
        const tmp = h; h = next; next = tmp;
        t += dt;
        steps++;
      }
      if (m0 > 0) drift = Math.max(drift, Math.abs(mass(h)/m0 - 1));
      frames.push(h.slice());
    }
    return {n, frames, steps, A, B, drift, min};
  }

  const Film = {solve, exact, coefficients, initial, defaults, scales};
  globalThis.Film = Film;
  if (typeof module !== "undefined" && module.exports) module.exports = Film;
})();
