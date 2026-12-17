// Checks a built warp_sim.wasm the way a page uses it.
// Run: node rust/warp_sim/test.mjs [path to the wasm]
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const path = process.env.WARP_SIM_WASM ?? "target/wasm32-unknown-unknown/wasm/warp_sim.wasm";
const compiled = new WebAssembly.Module(readFileSync(path));

function load() {
  const sim = new WebAssembly.Instance(compiled, {}).exports;
  return {
    sim,
    set: (...values) => new Float64Array(sim.memory.buffer, sim.settings(), 5).set(values),
    write(pairs) {
      const at = sim.points(pairs.length);
      new Float64Array(sim.memory.buffer, at, 2 * pairs.length).set(pairs.flat());
      return at;
    },
    read: (at, n) => Array.from(new Float64Array(sim.memory.buffer, at, n)),
  };
}

const near = (found, expected, share) =>
  assert.ok(Math.abs(found - expected) <= share * Math.abs(expected), `${found} is not ${expected}`);

const FLAT = 0, ALCUBIERRE = 1, TANH = 0, COMPACT = 1, STRETCHING = 0, ENERGY = 1;
const DONE = 0, BAD_SETTINGS = 1, BAD_REQUEST = 2;
const SOLAR_MASS_METRES = 1476.625;

test("it needs nothing from the page", () => {
  assert.deepEqual(WebAssembly.Module.imports(compiled), []);
  assert.equal(load().sim.abi(), 2);
});

test("both fields match the papers", () => {
  const { sim, set, write, read } = load();
  const [v, R, D, x, side] = [0.5, 100, 20, 60, 80];
  set(ALCUBIERRE, TANH, v, R, D);
  const s = 2 / D, r = Math.hypot(x, side);
  const slope = s * (Math.cosh(s * (r + R)) ** -2 - Math.cosh(s * (r - R)) ** -2) / (2 * Math.tanh(s * R));
  const at = write([[x, side], [-x, side], [0, 0]]);
  assert.equal(sim.field(STRETCHING, 3), DONE);
  const stretching = read(at, 3);
  near(stretching[0], v * (x / r) * slope, 1e-12);
  assert.ok(stretching[0] < 0 && stretching[1] > 0, "space contracts ahead and expands behind");
  write([[x, side], [-x, side], [0, 0]]);
  assert.equal(sim.field(ENERGY, 3), DONE);
  const energy = read(at, 3);
  near(energy[0], -(((v * slope * side) / r) ** 2) / (32 * Math.PI), 1e-12);
  assert.equal(energy[0], energy[1]);
  assert.ok(Math.abs(energy[2]) < 1e-18);
});

test("the sky is bluer ahead, redder behind, and dark where light cannot catch up", () => {
  const { sim, set, read } = load(), at = sim.points(181);
  set(ALCUBIERRE, TANH, 2, 100, 20);
  assert.equal(sim.sky(181), DONE);
  const sky = read(at, 362), from = (i) => sky[2 * i], shift = (i) => sky[2 * i + 1];
  near(shift(0), 3, 1e-9);
  near(shift(90), 1, 1e-9);
  for (let i = 0; i < 160; i++) assert.ok(Math.abs(shift(i) - (1 + 2 * Math.cos(from(i)))) < 1e-6, `${i}`);
  assert.ok(Math.abs(from(160) - 2 * Math.PI / 3) < 1e-3, "nothing comes from beyond 120 degrees at 2 c");
  assert.deepEqual([from(180), shift(180)], [-1, 0]);
  assert.deepEqual([sim.sky(1), sim.sky(182 * 2)], [BAD_REQUEST, BAD_REQUEST]);
  set(ALCUBIERRE, TANH, 11, 100, 20);
  assert.equal(sim.sky(181), BAD_SETTINGS);
});

test("the total matches the design's figures", () => {
  const { sim, set, read } = load();
  const at = sim.points(2);
  for (const [wall, expected] of [[TANH, -0.38], [COMPACT, -0.42]]) {
    set(ALCUBIERRE, wall, 1, 100, 1);
    assert.equal(sim.total(), DONE);
    const [net, positive, negative] = read(at, 3);
    assert.ok(Math.abs(net / SOLAR_MASS_METRES - expected) < 0.005, String(net));
    assert.deepEqual([positive, negative], [0, net]);
  }
  set(FLAT, TANH, 1, 100, 1);
  assert.equal(sim.total(), DONE);
  assert.deepEqual(read(at, 3), [0, 0, 0]);
});

test("bad settings give a status, not a number", () => {
  const { sim, set } = load();
  sim.points(10);
  assert.equal(sim.total(), BAD_SETTINGS, "nothing was set yet");
  const good = [ALCUBIERRE, TANH, 0.5, 100, 20];
  for (const [place, value] of [[0, 2], [0, 0.5], [1, -1], [2, 10.01], [2, NaN], [3, 9], [3, Infinity], [4, 0.05], [4, 41], [4, NaN]]) {
    set(...good.with(place, value));
    for (const call of [() => sim.total(), () => sim.field(ENERGY, 1), () => sim.rings(8, 200)]) {
      assert.equal(call(), BAD_SETTINGS, `setting ${place} = ${value}`);
    }
  }
  set(...good);
  assert.equal(sim.total(), DONE);
});

test("bad requests give a status", () => {
  const { sim, set } = load();
  set(ALCUBIERRE, TANH, 0.5, 100, 20);
  assert.equal(sim.total(), BAD_REQUEST, "no room was asked for yet");
  assert.equal(sim.points(0), 0);
  assert.equal(sim.points(1_000_001), 0);
  sim.points(10);
  assert.equal(sim.field(2, 1), BAD_REQUEST);
  assert.equal(sim.field(ENERGY, 0), BAD_REQUEST);
  assert.equal(sim.field(ENERGY, 11), BAD_REQUEST);
  assert.equal(sim.rings(21, 200), BAD_REQUEST);
  assert.equal(sim.rings(8, NaN), BAD_REQUEST);
});

test("a point that is not a number gives no number", () => {
  const { sim, set, write, read } = load();
  for (const wall of [TANH, COMPACT]) {
    set(ALCUBIERRE, wall, 0.5, 100, 20);
    const at = write([[NaN, 1], [Infinity, 0]]);
    assert.equal(sim.field(ENERGY, 2), DONE);
    assert.ok(read(at, 2).every(Number.isNaN));
  }
});

test("settings and answers survive the memory growing", () => {
  const { sim, set, write, read } = load();
  set(ALCUBIERRE, COMPACT, 2, 50, 5);
  write([[0, 50]]);
  sim.field(ENERGY, 1);
  const before = sim.memory.buffer;
  const at = sim.points(1_000_000);
  assert.notEqual(at, 0);
  assert.notEqual(sim.memory.buffer, before, "the old view is dead");
  write([[0, 50]]);
  assert.equal(sim.field(ENERGY, 1), DONE);
  near(read(at, 1)[0], -(4 / 25) / (32 * Math.PI), 1e-12);
});

test("a picture's worth of points is fast enough to follow a slider", (t) => {
  const { sim, set, write, read } = load();
  set(ALCUBIERRE, TANH, 0.5, 100, 0.1);
  const at = sim.points(28_800);
  assert.equal(sim.rings(120, 250), DONE);
  const rings = read(at, 120);
  const pairs = rings.flatMap((r) =>
    Array.from({ length: 240 }, (_, i) => [r * Math.cos((i * Math.PI) / 120), r * Math.sin((i * Math.PI) / 120)]));
  const times = [];
  for (let i = 0; i < 20; i++) {
    write(pairs);
    const start = performance.now();
    assert.equal(sim.field(ENERGY, pairs.length), DONE);
    assert.equal(sim.total(), DONE);
    times.push(performance.now() - start);
  }
  times.sort((a, b) => a - b);
  t.diagnostic(`field of 28,800 points and the total: median ${times[10].toFixed(2)} ms, worst ${times[19].toFixed(2)} ms`);
  assert.ok(times[10] < 50);
});
