// One worker = one petri dish. It trains on its own pool and reports gradients.
import { NP } from './codec.js';
const FOCUS = 7;
export async function dish(port, wasm, id) {
  const e = (await WebAssembly.instantiate(wasm)).instance.exports;
  const view = (p, n) => new Float32Array(e.memory.buffer, p, n);
  const net = view(e.net_ptr(), NP), grad = view(e.grad_ptr(), NP), target = view(e.target_ptr(), 4096);
  e.seed_rng((id + 1) * 7919 + (Date.now() % 65536));
  return msg => {
    if (msg.target) { target.set(msg.target); e.focus(FOCUS); e.set_seed(msg.seed[0], msg.seed[1]); e.pool_reset(); return; }
    net.set(msg.w);
    const loss = e.train(msg.batch, msg.steps, msg.injure);
    port.postMessage({ loss, grad: grad.slice() });
  };
}
