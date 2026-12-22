// Pre-trains the stem cell: weights that can become any drawing in about a minute.
// Reptile-style: each worker takes the current stem, learns one random doodle for a few
// steps, and the stem moves towards the average of where they ended up.
// Usage: node tools/pretrain.mjs out.json seconds [resume.json]
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
const wasm = readFileSync(new URL('../build/engine.wasm', import.meta.url)),
  NP = 3904,
  A = 3072,
  Hh = 64;
const R = Math.random,
  U = (a, b) => a + R() * (b - a);
function doodle() {
  // random blobby creature, supersampled premultiplied RGBA
  const shapes = [],
    pal = () => [R(), R(), R()].map((v) => (v < 0.2 ? 0 : v > 0.8 ? 1 : v));
  const sym = R() < 0.6;
  const add = (x, y, rx, ry, a, c, k) => {
    shapes.push([x, y, rx, ry, a, c, k]);
    if (sym && Math.abs(x - 16) > 1) shapes.push([32 - x, y, rx, ry, -a, c, k]);
  };
  const base = pal();
  add(U(14, 18), U(13, 19), U(5, 11), U(5, 11), U(0, 3), base, R() < 0.25 ? 1 : 0);
  for (let i = 0, n = 2 + R() * 5; i < n; i++)
    add(U(5, 27), U(5, 27), U(1.5, 6), U(1.5, 6), U(0, 3), R() < 0.4 ? base : pal(), R() < 0.25 ? 1 : 0);
  for (let i = 0, n = R() * 4; i < n; i++)
    add(U(8, 24), U(8, 22), U(1, 2.4), U(1, 2.4), 0, R() < 0.5 ? [0.08, 0.08, 0.12] : pal(), 0);
  for (let i = 0, n = R() * 4; i < n; i++) add(U(6, 26), U(6, 26), U(3, 9), U(0.8, 1.6), U(0, 3), pal(), 1);
  const T = new Float32Array(4096),
    S = 3;
  for (let j = 0; j < 32; j++)
    for (let i = 0; i < 32; i++)
      for (let v = 0; v < S; v++)
        for (let u = 0; u < S; u++) {
          const x = i + (u + 0.5) / S,
            y = j + (v + 0.5) / S;
          let c = null;
          if (x > 1.5 && y > 1.5 && x < 30.5 && y < 30.5)
            for (const [cx, cy, rx, ry, a, col, k] of shapes) {
              const dx = x - cx,
                dy = y - cy,
                p = (dx * Math.cos(a) + dy * Math.sin(a)) / rx,
                q = (-dx * Math.sin(a) + dy * Math.cos(a)) / ry;
              if (k ? Math.max(Math.abs(p), Math.abs(q)) < 0.9 : p * p + q * q < 1) c = col;
            }
          if (c) {
            const o = (j * 32 + i) * 4;
            for (let k = 0; k < 3; k++) T[o + k] += c[k] / 9;
            T[o + 3] += 1 / 9;
          }
        }
  // centre must be alive for the seed to survive
  return T[(16 * 32 + 16) * 4 + 3] > 0.5 ? T : doodle();
}
if (!isMainThread) {
  const e = (await WebAssembly.instantiate(wasm)).instance.exports,
    F = (p, n) => new Float32Array(e.memory.buffer, p, n);
  const net = F(e.net_ptr(), NP),
    gr = F(e.grad_ptr(), NP);
  e.seed_rng(workerData * 7919 + (Date.now() & 65535));
  parentPort.on('message', ({ w, v0, K, lr, aux }) => {
    net.set(w);
    const m = new Float32Array(NP),
      v = v0.slice();
    let last = 0;
    F(e.target_ptr(), 4096).set(doodle()); e.focus(0);
    e.set_compass(aux);
    e.pool_reset();
    for (let it = 1; it <= K; it++) {
      const l = e.train(2, 36 + Math.floor(R() * 20), it > K * 0.4 ? 1 : 0);
      if (it > K - 8) last += l / 8;
      const g = gr.slice();
      for (const [a, b] of [
        [0, A],
        [A, A + Hh],
        [A + Hh, NP],
      ]) {
        let n = 0;
        for (let i = a; i < b; i++) n += g[i] * g[i];
        n = Math.sqrt(n) + 1e-8;
        for (let i = a; i < b; i++) g[i] /= n;
      }
      for (let i = 0; i < NP; i++) {
        m[i] = 0.9 * m[i] + 0.1 * g[i];
        v[i] = 0.995 * v[i] + 0.005 * g[i] * g[i];
        net[i] -= (lr * (m[i] / (1 - 0.9 ** it))) / (Math.sqrt(v[i]) + 1e-5);
      }
    }
    parentPort.postMessage({ w: net.slice(), v, l: last });
  });
} else {
  const out = process.argv[2],
    SECS = +process.argv[3],
    init = process.argv[4];
  const t0 = Date.now();
  const gs = () => Math.sqrt(-2 * Math.log(R() + 1e-9)) * Math.cos(6.283 * R());
  let w = new Float32Array(NP),
    v = new Float32Array(NP).fill(1e-4);
  for (let i = 0; i < A; i++) w[i] = gs() * 0.1667;
  if (init) {
    const j = JSON.parse(readFileSync(init));
    w.set(j.w);
    v.set(j.v);
  }
  const ws = [1, 2, 3, 4].map((i) => new Worker(new URL(import.meta.url), { workerData: i }));
  let ema = 0,
    k = 0,
    nx = 0;
  while (Date.now() - t0 < SECS * 1000) {
    const f = (Date.now() - t0) / 1000 / SECS,
      K = init ? 80 : f < 0.3 ? 25 : 50;
    const rs = await Promise.all(
      ws.map(
        (x) =>
          new Promise((r) => {
            x.once('message', r);
            x.postMessage({ w, v0: v, K, lr: init ? 0.003 : 0.004, aux: init ? 0.5 : 1 });
          }),
      ),
    );
    const eps = init ? 0.6 * (1 - f) + 0.08 : 0.9 - 0.4 * f;
    let l = 0;
    for (const r of rs) l += r.l / 4;
    const d = new Float32Array(NP),
      dv = new Float32Array(NP);
    for (const r of rs)
      for (let i = 0; i < NP; i++) {
        d[i] += (r.w[i] - w[i]) / 4;
        dv[i] += r.v[i] / 4;
      }
    for (let i = 0; i < NP; i++) w[i] += eps * d[i];
    v = dv;
    k++;
    ema = k == 1 ? l : 0.9 * ema + 0.1 * l;
    if (f > nx) {
      nx += 0.1;
      console.log(k, (((Date.now() - t0) / 1000) | 0) + 's', ema.toFixed(4));
      writeFileSync(out, JSON.stringify({ w: [...w], v: [...v] }));
    }
  }
  writeFileSync(out, JSON.stringify({ w: [...w], v: [...v] }));
  console.log('done', k, ema);
  process.exit();
}
