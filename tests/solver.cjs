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

if (process.argv.includes("--fields")) {
  // A one-line JSON header followed by 41 raw Float64 frames and one exact cap.
  const options = JSON.parse(fs.readFileSync(0, "utf8"));
  const {frames, ...meta} = check(options);
  process.stdout.write(JSON.stringify(meta) + "\n");
  for (const field of [...frames, Film.exact(options, 1)])
    process.stdout.write(Buffer.from(field.buffer));
} else {
  assert.equal(globalThis.Film, Film);
  const run = check({});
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
  console.log("Node tests passed: shapes, periodic sampling, positivity, volume, maximum principle.");
}
