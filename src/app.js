import { NP, encode, decode, quantize } from './codec.js';
import { Learner } from './learner.js';

/* global WASM, STEM, ZOO, WORKER_SRC */
const SIDE = 32, PAD = 34, CH = 12, PRACTICE = 1200;
const $ = id => document.getElementById(id);
const bytes = b64 => Uint8Array.from(atob(b64), c => c.charCodeAt(0));
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

const wasm = bytes(WASM);
const stemBytes = new Float32Array(bytes(STEM).buffer);
const stem = { w: stemBytes.slice(0, NP), v: stemBytes.slice(NP) };

const tank = $('tank'), ink = tank.getContext('2d');
const paper = document.createElement('canvas');
paper.width = paper.height = 320;
const pen = paper.getContext('2d', { willReadFrequently: true });

let e, net, live;                      // the engine that drives the creature on screen
let mode = 'alive', seed = [16, 16], genome = null, target = null;
let learner = null, crew = [], started = 0, age = 0, colour = '#ff9db8', erasing = false;
let history = [], last = null, frame = 0, mine = false, filming = null;

const say = t => { $('hint').textContent = t; };

function show(next) {
  mode = next;
  for (const el of document.querySelectorAll('[data-mode]')) el.hidden = el.dataset.mode !== next;
  tank.setAttribute('aria-label', next === 'draw' ? 'Drawing area' : 'The creature. Drag across it to cut it.');
}

// ---------- drawing cells ----------
const byte = v => Math.max(0, Math.min(255, Math.round(v * 255)));
function paint(c, size, get, opts = {}) {
  const u = size / SIDE;
  for (let y = 0; y < SIDE; y++) for (let x = 0; x < SIDE; x++) {
    const p = get(x, y), a = Math.max(0, Math.min(1, p[3]));
    if (a < 0.18) {
      if (opts.dots) { c.fillStyle = '#2a14301f'; c.beginPath(); c.arc((x + .5) * u, (y + .5) * u, u * .08, 0, 7); c.fill(); }
      continue;
    }
    c.fillStyle = `rgb(${byte(p[0] / a)},${byte(p[1] / a)},${byte(p[2] / a)})`;
    c.beginPath();
    c.arc((x + .5) * u, (y + .5) * u, u * (.14 + .4 * a), 0, 7);
    c.fill();
  }
}
const liveCell = (x, y) => { const i = ((y + 1) * PAD + x + 1) * CH; return live.subarray(i, i + 4); };
const cellOf = t => (x, y) => t.subarray((y * SIDE + x) * 4, (y * SIDE + x) * 4 + 4);

// The drawing, shrunk to one colour per cell, with alpha multiplied in.
function readPaper() {
  const d = pen.getImageData(0, 0, 320, 320).data, t = new Float32Array(SIDE * SIDE * 4);
  for (let y = 0; y < 320; y++) for (let x = 0; x < 320; x++) {
    const i = (y * 320 + x) * 4, a = d[i + 3] / 255;
    if (!a) continue;
    const o = ((y / 10 | 0) * SIDE + (x / 10 | 0)) * 4;
    for (let k = 0; k < 3; k++) t[o + k] += d[i + k] / 255 * a / 100;
    t[o + 3] += a / 100;
  }
  return t;
}

// Cells spread only by touch. Find the first cell, and count what it can reach.
function anatomy(t) {
  const solid = i => t[i * 4 + 3] > 0.3, all = [];
  for (let i = 0; i < SIDE * SIDE; i++) if (solid(i)) all.push(i);
  if (!all.length) return { size: 0, loose: 0 };
  const seen = new Set();
  let best = [];
  for (const s of all) {
    if (seen.has(s)) continue;
    const part = [s]; seen.add(s);
    for (let h = 0; h < part.length; h++) {
      const x = part[h] % SIDE, y = part[h] / SIDE | 0;
      for (let j = -1; j <= 1; j++) for (let k = -1; k <= 1; k++) {
        const X = x + k, Y = y + j, n = Y * SIDE + X;
        if (X >= 0 && Y >= 0 && X < SIDE && Y < SIDE && solid(n) && !seen.has(n)) { seen.add(n); part.push(n); }
      }
    }
    if (part.length > best.length) best = part;
  }
  const mid = f => best.reduce((s, i) => s + f(i), 0) / best.length;
  const mx = mid(i => i % SIDE), my = mid(i => i / SIDE | 0);
  let at = best[0], d = 1e9;
  for (const i of best) {
    const q = (i % SIDE - mx) ** 2 + ((i / SIDE | 0) - my) ** 2 - (t[i * 4 + 3] > .9 ? 1 : 0);
    if (q < d) { d = q; at = i; }
  }
  return { size: best.length, loose: all.length - best.length, seed: [at % SIDE, at / SIDE | 0] };
}

// ---------- life ----------
function wake(w, at) {
  net.set(w); seed = at;
  e.set_seed(at[0], at[1]); e.live_seed(); age = 0;
}
function meet(g, hint) { genome = g; wake(g.w, g.seed); show('alive'); $('more').hidden = !mine; say(hint); }

function tick() {
  requestAnimationFrame(tick);
  frame++;
  if (filming) return filming();
  ink.clearRect(0, 0, 768, 768);
  if (mode === 'draw') return paint(ink, 768, cellOf(readPaperIfChanged()), { dots: true });
  if (frame % 2 === 0) {
    e.live_step(1); age++;
    let sum = 0;
    for (let y = 0; y < SIDE; y++) for (let x = 0; x < SIDE; x++) sum += liveCell(x, y)[3];
    const lost = !Number.isFinite(sum) || sum < 0.5 && age > 20;
    if (lost || mode === 'train' && age > 130) { e.live_seed(); age = 0; }
  }
  paint(ink, 768, liveCell);
}

let cached = null;
const readPaperIfChanged = () => cached || (cached = readPaper());
const touched = () => { cached = null; };

// ---------- learning ----------
function hire() {
  if (crew.length) return;
  const url = URL.createObjectURL(new Blob([WORKER_SRC], { type: 'text/javascript' }));
  const n = Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) - 1));
  for (let i = 0; i < n; i++) {
    const w = new Worker(url);
    w.postMessage({ wasm, id: i });
    crew.push(w);
  }
}
const ask = (w, job) => new Promise((ok, no) => { w.onmessage = m => ok(m.data); w.onerror = no; w.postMessage(job); });

async function learn(more) {
  hire();
  if (!more) {
    for (const w of crew) w.postMessage({ target, seed });
    learner = new Learner(stem, PRACTICE);
  } else learner.extend(PRACTICE);
  const me = learner, first = me.it;
  mine = true;
  show('train');
  const g = $('goal').getContext('2d');
  g.clearRect(0, 0, 128, 128); paint(g, 128, cellOf(target));
  wake(quantize(me.w).w, seed);
  say('This is it practising. You can cut it already.');
  started = performance.now();
  const batch = crew.length >= 4 ? 1 : crew.length >= 2 ? 2 : 3;
  try {
    while (!me.done && learner === me) {
      const job = { ...me.job(), batch };
      me.apply(await Promise.all(crew.map(w => ask(w, job))));
      const f = (me.it - first) / (me.total - first);
      net.set(job.w);
      if (me.it % 5 === 0) {
        $('bar').value = f;
        const left = (performance.now() - started) / f * (1 - f) / 1000;
        $('stage').textContent = f < .25 ? 'Learning to grow' : f < .75 ? 'Learning to heal' : 'Finishing touches';
        $('eta').textContent = me.it - first < 20 ? '' : left > 60 ? `About ${Math.ceil(left / 60)} minutes left` : `About ${Math.max(1, Math.round(left))} seconds left`;
      }
    }
  } catch (err) {
    console.error(err);
    learner = null; show('draw');
    return say('Training stopped because of an error. Your drawing is still here, so you can try again.');
  }
  if (learner !== me) return;
  const code = encode(me.w, seed), g2 = decode(code);
  history = [];
  meet(g2, 'It’s alive. Drag across it to cut it.');
  location.replace('#' + code);
}

// ---------- pointer ----------
const spot = ev => { const r = tank.getBoundingClientRect(); return [(ev.clientX - r.left) / r.width, (ev.clientY - r.top) / r.height]; };
function mark([x, y]) {
  const [a, b] = last || [x, y];
  if (mode === 'draw') {
    pen.globalCompositeOperation = erasing ? 'destination-out' : 'source-over';
    pen.strokeStyle = colour; pen.lineCap = pen.lineJoin = 'round'; pen.lineWidth = $('size').value * 10;
    pen.beginPath(); pen.moveTo(a * 320, b * 320); pen.lineTo(x * 320 + .01, y * 320); pen.stroke();
    touched();
  } else {
    const n = Math.max(1, Math.ceil(Math.hypot(x - a, y - b) * SIDE));
    for (let i = 0; i <= n; i++) e.live_wound((a + (x - a) * i / n) * SIDE, (b + (y - b) * i / n) * SIDE, 2.2);
  }
  last = [x, y];
}
const remember = () => { history.push(pen.getImageData(0, 0, 320, 320)); if (history.length > 30) history.shift(); };
tank.addEventListener('pointerdown', ev => {
  if (filming) return;
  try { tank.setPointerCapture(ev.pointerId); } catch {}
  if (mode === 'draw') { remember(); say(''); }
  last = null; mark(spot(ev));
});
tank.addEventListener('pointermove', ev => { if (last) for (const p of ev.getCoalescedEvents?.() || [ev]) mark(spot(p)); });
for (const t of ['pointerup', 'pointercancel', 'lostpointercapture']) tank.addEventListener(t, () => { last = null; });

// ---------- buttons ----------
const COLOURS = [['Pink', '#ff9db8'], ['Red', '#e5334f'], ['Orange', '#ff8a2b'], ['Yellow', '#ffd23f'], ['Green', '#43b55c'], ['Teal', '#17a2a2'], ['Blue', '#3b7bea'], ['Purple', '#8a4fd3'],
  ['Skin', '#ffd3b0'], ['Tan', '#c98d5b'], ['Brown', '#7a4a2b'], ['White', '#ffffff'], ['Light grey', '#c9ced6'], ['Grey', '#7d8794'], ['Dark blue', '#26356b'], ['Black', '#1c1622']];
for (const [name, hex] of COLOURS) {
  const b = document.createElement('button');
  b.style.background = hex; b.title = name;
  b.setAttribute('role', 'radio'); b.setAttribute('aria-label', name); b.setAttribute('aria-checked', hex === colour);
  b.onclick = () => {
    colour = hex; setErase(false);
    for (const o of $('swatches').children) o.setAttribute('aria-checked', o === b);
  };
  $('swatches').append(b);
}
const setErase = on => { erasing = on; $('erase').setAttribute('aria-pressed', on); };
$('erase').onclick = () => setErase(!erasing);
$('undo').onclick = () => { const p = history.pop(); if (p) { pen.putImageData(p, 0, 0); touched(); } };
$('clear').onclick = () => { remember(); pen.clearRect(0, 0, 320, 320); touched(); };
$('emoji').oninput = ev => {
  const ch = ev.target.value.trim();
  if (!ch) return;
  remember();
  pen.globalCompositeOperation = 'source-over';
  pen.clearRect(0, 0, 320, 320);
  pen.font = '230px "Apple Color Emoji","Segoe UI Emoji","Noto Color Emoji",sans-serif';
  pen.fillStyle = colour; pen.textAlign = 'center'; pen.textBaseline = 'alphabetic';
  const m = pen.measureText(ch), k = Math.min(1, 270 / Math.max(m.width, 1));
  pen.save(); pen.translate(160, 160); pen.scale(k, k);
  pen.fillText(ch, 0, (m.actualBoundingBoxAscent - m.actualBoundingBoxDescent) / 2);
  pen.restore();
  touched(); say('');
};
$('draw').onclick = () => { $('emoji').value = ''; show('draw'); say('Draw here. Thick shapes work best.'); };
$('cancel').onclick = () => meet(genome, 'Drag across it to cut it.');
$('grow').onclick = () => {
  const t = readPaper(), a = anatomy(t);
  if (a.size < 20) return say(a.size ? 'That is a little small. Draw it bigger.' : 'Draw something first.');
  if (a.loose > 2) return say('Cells spread by touch, so connect the loose parts first.');
  target = t; seed = a.seed;
  learn(false);
};
$('more').onclick = () => learn(true);
$('stop').onclick = () => { if (learner) learner.total = learner.it; };
$('half').onclick = () => {
  for (let y = 0; y <= SIDE; y++) for (let x = seed[0] + 3; x < SIDE + 2; x += 1.5) e.live_wound(x, y, 1.5);
};
$('regrow').onclick = () => { e.live_seed(); age = 0; };
$('share').onclick = async () => {
  const url = location.href.split('#')[0] + '#' + genome.code;
  try { await navigator.clipboard.writeText(url); say('Link copied. The whole creature is inside it.'); }
  catch { location.replace(url); say('Copy the link from your address bar. The whole creature is inside it.'); }
};

// An 8 second film: one cell, a creature, a cut, a creature again.
$('clip').onclick = () => {
  const type = ['video/mp4;codecs=avc1.42E01F', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm'].find(t => window.MediaRecorder?.isTypeSupported(t));
  if (!type) return say('This browser can’t record video. Try a screen recording instead.');
  const c = document.createElement('canvas'), k = c.getContext('2d');
  c.width = c.height = 1080;
  const rec = new MediaRecorder(c.captureStream(30), { mimeType: type, videoBitsPerSecond: 9e6 }), parts = [];
  rec.ondataavailable = d => parts.push(d.data);
  rec.onstop = () => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob(parts, { type }));
    a.download = 'my-axolittle.' + (type.includes('mp4') ? 'mp4' : 'webm');
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1e4);
    say('Saved to your downloads.');
  };
  const t0 = performance.now(); let cut = false, prev = 0;
  e.live_seed(); say('Recording 8 seconds…'); $('clip').disabled = true;
  filming = () => {
    const t = (performance.now() - t0) / 1000;
    if (t > .6 && t - prev > 1 / 30) { e.live_step(1); prev = t; }
    if (t > 4.4 && !cut) { cut = true; $('half').onclick(); }
    k.fillStyle = '#f4fbf9'; k.fillRect(0, 0, 1080, 1080);
    k.save(); k.translate(90, 40); paint(k, 900, liveCell); k.restore();
    k.fillStyle = '#2a1430'; k.textAlign = 'center'; k.font = '700 40px ui-rounded, system-ui, sans-serif';
    k.fillText(t < 4.4 ? mine ? 'I drew this. An AI grows it from one cell.' : 'A tiny AI grows this from one cell.' : 'Cut it, and it heals.', 540, 1010);
    ink.clearRect(0, 0, 768, 768); paint(ink, 768, liveCell);
    if (t > 8.2) { filming = null; $('clip').disabled = false; rec.stop(); }
  };
  rec.start();
};

for (const [name, code] of ZOO) {
  const b = document.createElement('button');
  b.textContent = name;
  b.onclick = () => { mine = false; meet(decode(code), 'Drag across it to cut it.'); };
  $('zoo').append(b);
}

(async () => {
  try {
    e = (await WebAssembly.instantiate(wasm)).instance.exports;
  } catch {
    return say('This browser is too old to run the engine. Try a recent Chrome, Safari, Firefox or Edge.');
  }
  net = new Float32Array(e.memory.buffer, e.net_ptr(), NP);
  live = new Float32Array(e.memory.buffer, e.live_ptr(), PAD * PAD * CH);
  e.seed_rng(Date.now() >>> 0 || 1);
  const open = () => {
    const code = location.hash.slice(1), g = code && decode(code);
    if (code && !g) return meet(decode(ZOO[0][1]), 'That link is cut short, so here is an axolotl instead.');
    meet(g || decode(ZOO[0][1]), g ? 'Someone grew this. Drag across it to cut it.' : 'Drag across it to cut it.');
  };
  open();
  addEventListener('hashchange', () => { if (location.hash.slice(1) !== genome.code) { mine = false; open(); } });
  tick();
})();
