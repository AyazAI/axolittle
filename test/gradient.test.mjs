import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
const wasm = readFileSync(new URL('../build/engine.wasm', import.meta.url));

test('hand-written backprop matches finite differences', async () => {
  const { instance: { exports: e } } = await WebAssembly.instantiate(wasm);
  const NP = e.n_params();
  assert.equal(NP, 3904);
  const net = new Float32Array(e.memory.buffer, e.net_ptr(), NP);
  const grad = new Float32Array(e.memory.buffer, e.grad_ptr(), NP);
  const target = new Float32Array(e.memory.buffer, e.target_ptr(), 32 * 32 * 4);
  let s = 7; const r = () => ((s = (s * 48271) % 2147483647) / 2147483647) * 2 - 1;
  for (let i = 0; i < NP; i++) net[i] = r() * 0.12;
  for (let i = 0; i < target.length; i++) target[i] = r() * 0.5 + 0.5;
  e.focus(0);
  e.live_seed(); e.live_step(6);
  e.check(5, 99);
  const g = grad.slice();
  const order = [...g.keys()].sort((a, b) => Math.abs(g[b]) - Math.abs(g[a]));
  const picks = [...order.slice(0, 12), ...order.filter(i => i >= 3072 && i < 3136).slice(0, 4), ...order.filter(i => i < 3072).slice(0, 12)];
  for (const i of picks) {
    const w = net[i], h = 2e-3;
    net[i] = w + h; const up = e.check(5, 99);
    net[i] = w - h; const dn = e.check(5, 99);
    net[i] = w;
    const num = (up - dn) / (2 * h);
    assert.ok(Math.abs(num - g[i]) < 0.05 * Math.abs(g[i]) + 2e-4, `param ${i}: analytic ${g[i]} numeric ${num}`);
  }
});
