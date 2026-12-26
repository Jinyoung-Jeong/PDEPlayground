// AI use: OpenAI Codex assisted with these solver tests and the NumPy bridge.
// Run with node tests/solver.cjs. No package installation is needed.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const Film = require("../docs/solver.js");

function check(options) {
  const run = Film.solve(options);
  const n = options.n ?? 96;
  assert.equal(run.n, n);
  assert.equal(run.frames.length, 41);
  assert.ok(run.drift < 1e-11 && run.min >= 0);
  assert.ok(Number.isInteger(run.steps) && run.steps >= 40);
  let peak = Infinity;
  for (const h of run.frames) {
    assert.ok(h instanceof Float64Array && h.length === n*n);
    let max = 0;
    for (const v of h) {
      assert.ok(Number.isFinite(v) && v >= 0);
      max = Math.max(max, v);
    }
    assert.ok(max <= peak + 1e-13, "Maximum principle violated");
    peak = max;
  }
  return run;
}

function checkProjection() {
  const m = 128;
  for (const c of [30, 0]) {
    const disk = new Float64Array(m*m);
    for (let y=0; y<m; y++) for (let x=0; x<m; x++) {
      const dx = Math.abs(x+0.5-c), dy = Math.abs(y+0.5-c);
      if (Math.hypot(Math.min(dx,m-dx), Math.min(dy,m-dy)) < 2) disk[y*m+x] = 1;
    }
    const volume = h => 160 * h.reduce((a, v) => a+v, 0) / h.length;
    assert.equal(volume(disk), 0.1171875);
    for (const n of [64, 96, 128, 151]) {
      const field = Film.initial({n, shape:"custom", custom:disk});
      assert.ok(Math.abs(volume(field)-volume(disk)) < 1e-14);
      assert.ok(field.every(z => z >= 0 && z <= 1));
      if (c === 0) assert.ok(field[0] > 0 && field[n*n-1] > 0);
      if (n === m) assert.notEqual(field, disk);
    }
  }
}

function checkFront(run) {
  const empty = new Float64Array(64);
  assert.ok(Number.isNaN(Film.frontMetrics(empty,8).xCm));
  empty[2] = 0.02;  // Include the threshold and use the downstream face.
  assert.equal(Film.frontMetrics(empty,8).xCm,7.5);
  empty[7] = 1;
  assert.ok(Number.isNaN(Film.frontMetrics(empty,8).xCm));
  const trajectory = run.frames.map(f => Film.frontMetrics(f, run.n).xCm);
  assert.ok(trajectory.every((x,i) => Number.isFinite(x) && (!i || x >= trajectory[i-1])));
  assert.deepEqual([trajectory[0], trajectory[20], trajectory[40]], [8.75, 11.875, 20*65/96]);
  const flat = check({angle:0});
  const r = Film.frontMetrics(flat.frames[40], flat.n).radiusCm;
  assert.ok(Math.abs(r-3.596017119844745) < 1e-12);
  assert.ok(Math.abs(Film.exactRadiusCm({},1)-3.5360305294835825) < 1e-12);
}

if (process.argv.includes("--fields")) {
  // A one-line JSON header followed by 41 raw Float64 frames and one exact cap.
  const options = JSON.parse(fs.readFileSync(0, "utf8"));
  const {frames, ...meta} = check(options);
  if (options.shape === "cap") {
    const fronts = frames.map(h => Film.frontMetrics(h, meta.n));
    meta.xCm = fronts.map(f => f.xCm);
    meta.radiusCm = fronts.map(f => f.radiusCm);
    meta.exactRadiusCm = frames.map((_, k) => Film.exactRadiusCm(options, k/40));
  }
  process.stdout.write(JSON.stringify(meta) + "\n");
  for (const field of [...frames, Film.exact(options, 1)])
    process.stdout.write(Buffer.from(field.buffer));
} else {
  assert.equal(globalThis.Film, Film);
  const run = check({});
  checkProjection();
  checkFront(run);
  assert.deepEqual(run.frames[0], Film.exact({}, 0));
  assert.equal(Film.coefficients({angle: 0}).A, 0);
  check({shape: "prewet", angle: 24});
  check({n: 64, shape: "twin", angle: 45, nu: 1000});
  check({n: 128, shape: "gaussian", angle: 0, nu: 5000});
  const brush = new Float64Array(128*128);
  const blank = check({n: 64, shape: "custom", custom: brush});
  assert.ok(blank.frames[40].every(v => v === 0));
  brush.fill(0.5);
  const constant = check({n: 96, shape: "custom", custom: brush});
  assert.ok(constant.frames[40].every(v => v === 0.5));
  brush.fill(0);
  brush[0] = 1;
  const sampled = Film.initial({n: 64, shape: "custom", custom: brush});
  assert.equal(sampled[0], 0.25);
  assert.equal(sampled[1], 0);
  const invalid = new Float64Array([-1, 0, 0, 1]);
  assert.throws(() => Film.solve({shape:"custom", custom:invalid}), RangeError);
  console.log("Node tests passed: shapes, conservative projection, front, positivity, volume, maximum principle.");
}
