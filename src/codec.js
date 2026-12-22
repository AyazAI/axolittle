// The whole creature travels in the link: one base64 character per weight.
export const NP = 3904;
export const GROUPS = [[0, 3072], [3072, 3136], [3136, 3904]];
const ABC = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_';
const ROWS = 64;                       // one scale per hidden unit, for each side of it

// Weight i belongs to hidden unit u. Units differ a lot in size, so each gets its own scale.
const unit = i => i < 3136 ? i % ROWS : ROWS + Math.floor((i - 3136) / 12);
const scaleOf = q => 0.01 * Math.pow(1.13, q);

export function quantize(w) {
  const top = new Float32Array(ROWS * 2);
  for (let i = 0; i < NP; i++) top[unit(i)] = Math.max(top[unit(i)], Math.abs(w[i]));
  const s = Array.from(top, t => Math.min(63, Math.max(0, Math.ceil(Math.log(Math.max(t, 1e-6) / 0.01) / Math.log(1.13)))));
  const q = new Uint8Array(NP), out = new Float32Array(NP);
  for (let i = 0; i < NP; i++) {
    const k = scaleOf(s[unit(i)]);
    // Square-root spacing: finer steps near zero, where most weights live.
    const v = Math.sign(w[i]) * Math.sqrt(Math.min(1, Math.abs(w[i]) / k));
    q[i] = Math.round(v * 31) + 31;
    const r = (q[i] - 31) / 31;
    out[i] = Math.sign(r) * r * r * k;
  }
  return { s, q, w: out };
}

export function encode(w, seed = [16, 16]) {
  const { s, q } = quantize(w);
  let t = ABC[seed[0]] + ABC[seed[1]];
  for (const v of s) t += ABC[v];
  for (const v of q) t += ABC[v];
  return t;
}

export function decode(text) {
  if (typeof text !== 'string' || text.length !== 2 + ROWS * 2 + NP) return null;
  const v = Array.from(text, c => ABC.indexOf(c));
  if (v.includes(-1) || v[0] > 31 || v[1] > 31) return null;
  const s = v.slice(2, 2 + ROWS * 2), q = v.slice(2 + ROWS * 2), w = new Float32Array(NP);
  for (let i = 0; i < NP; i++) {
    const r = (Math.min(62, q[i]) - 31) / 31;
    w[i] = Math.sign(r) * r * r * scaleOf(s[unit(i)]);
  }
  return { w, seed: [v[0], v[1]], code: text };
}
