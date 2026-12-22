import { NP, GROUPS, quantize } from './codec.js';

// Adam over gradients gathered from every worker. The last stretch trains through
// the rounding used by the share link, so the creature in the link is the creature you saw.
export class Learner {
  constructor(stem, total) {
    this.w = stem.w.slice();
    this.v = stem.v.slice();
    this.m = new Float32Array(NP);
    this.it = 0;
    this.total = total;
    this.loss = 0;
  }
  get progress() { return Math.min(1, this.it / this.total); }
  get done() { return this.it >= this.total; }
  extend(n) { this.total = this.it + n; this.from = this.it; }

  // What the workers should do next.
  job() {
    const f = this.phase();
    const w = f > 0.75 ? quantize(this.w).w : this.w.slice();
    return { w, steps: 36 + Math.floor(Math.random() * 20), injure: this.from || f > 0.25 ? 1 : 0 };
  }
  phase() { const a = this.from || 0; return (this.it - a) / (this.total - a); }

  apply(results) {
    const g = new Float32Array(NP);
    let loss = 0;
    for (const r of results) {
      loss += r.loss / results.length;
      for (let i = 0; i < NP; i++) g[i] += r.grad[i];
    }
    if (!Number.isFinite(loss)) { this.it++; return; }
    for (const [a, b] of GROUPS) {
      let n = 0;
      for (let i = a; i < b; i++) n += g[i] * g[i];
      n = Math.sqrt(n) + 1e-8;
      for (let i = a; i < b; i++) g[i] /= n;
    }
    const lr = (this.from ? 0.0015 : Learner.LR) * (0.04 + 0.48 * (1 + Math.cos(Math.PI * this.phase())));
    this.it++;
    const fix = 1 - Math.pow(0.9, this.it);
    for (let i = 0; i < NP; i++) {
      this.m[i] = 0.9 * this.m[i] + 0.1 * g[i];
      this.v[i] = 0.995 * this.v[i] + 0.005 * g[i] * g[i];
      this.w[i] -= lr * (this.m[i] / fix) / (Math.sqrt(this.v[i]) + 1e-6);
    }
    this.loss = this.it === 1 ? loss : 0.95 * this.loss + 0.05 * loss;
  }
}
Learner.LR = 0.003;
