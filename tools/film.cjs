// Renders the demo film from a real training run. Usage: node tools/film.cjs run.json outdir
// run.json: { strokes, snaps: [link codes during training], code: final link code, star: link code for the last card }
const { chromium } = require('playwright'), fs = require('fs'), path = require('path');
const root = path.join(__dirname, '..'), run = JSON.parse(fs.readFileSync(process.argv[2])), out = process.argv[3];
const codec = fs.readFileSync(root + '/src/codec.js', 'utf8').replace(/^export /gm, '');
const mark = fs.readFileSync(root + '/index.html', 'utf8').match(/<svg viewBox.*?<\/svg>/s)[0].replace('<svg', '<svg xmlns="http://www.w3.org/2000/svg" width="940" height="162"');
(async () => {
  const b = await chromium.launch(), p = await b.newPage();
  await p.setContent('<canvas id=c width=1080 height=1080></canvas>');
  await p.addScriptTag({ content: codec });
  await p.evaluate(async ({ wasm, run, mark }) => {
    const e = (await WebAssembly.instantiate(Uint8Array.from(atob(wasm), c => c.charCodeAt(0)))).instance.exports;
    const net = new Float32Array(e.memory.buffer, e.net_ptr(), NP), live = new Float32Array(e.memory.buffer, e.live_ptr(), 34 * 34 * 12);
    const c = document.getElementById('c'), k = c.getContext('2d'), logo = new Image();
    logo.src = 'data:image/svg+xml,' + encodeURIComponent(mark); await logo.decode();
    e.seed_rng(11);
    const load = code => { const g = decode(code); net.set(g.w); e.set_seed(...g.seed); e.live_seed(); };
    const by = v => Math.max(0, Math.min(255, Math.round(v * 255)));
    const cells = (get, X, Y, S, dots) => {
      const u = S / 32;
      for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) {
        const q = get(x, y), a = Math.max(0, Math.min(1, q[3]));
        if (a < .18) { if (dots) { k.fillStyle = '#2a14301f'; k.beginPath(); k.arc(X + (x + .5) * u, Y + (y + .5) * u, u * .08, 0, 7); k.fill(); } continue; }
        k.fillStyle = `rgb(${by(q[0] / a)},${by(q[1] / a)},${by(q[2] / a)})`;
        k.beginPath(); k.arc(X + (x + .5) * u, Y + (y + .5) * u, u * (.14 + .4 * a), 0, 7); k.fill();
      }
    };
    const liveCell = (x, y) => { const i = ((y + 1) * 34 + x + 1) * 12; return live.subarray(i, i + 4); };
    const paper = document.createElement('canvas'); paper.width = paper.height = 320;
    const pen = paper.getContext('2d', { willReadFrequently: true }); pen.lineCap = pen.lineJoin = 'round';
    const C = { Purple: '#8a4fd3', Yellow: '#ffd23f', White: '#fff', Black: '#1c1622' };
    const segs = [];
    for (const [n, s, q] of run.strokes) for (let i = 1; i < q.length; i++) {
      const m = Math.max(2, Math.ceil(Math.hypot(q[i][0] - q[i - 1][0], q[i][1] - q[i - 1][1]) / .03));
      for (let j = 0; j < m; j++) segs.push([C[n], s * 10, ...[j / m, (j + 1) / m].flatMap(f => [0, 1].map(d => 320 * (q[i - 1][d] + (q[i][d] - q[i - 1][d]) * f)))]);
    }
    const read = () => { const d = pen.getImageData(0, 0, 320, 320).data, t = new Float32Array(4096);
      for (let y = 0; y < 320; y++) for (let x = 0; x < 320; x++) { const i = (y * 320 + x) * 4, a = d[i + 3] / 255, o = ((y / 10 | 0) * 32 + (x / 10 | 0)) * 4; for (let z = 0; z < 3; z++) t[o + z] += d[i + z] / 255 * a / 100; t[o + 3] += a / 100; } return t; };
    const base = (text, sub) => {
      k.fillStyle = '#b9e3dc'; k.fillRect(0, 0, 1080, 1080);
      k.fillStyle = '#f4fbf9'; k.beginPath(); k.roundRect(100, 40, 880, 880, 56); k.fill();
      k.lineWidth = 14; k.strokeStyle = '#7cc3b8'; k.stroke();
      k.fillStyle = '#2a1430'; k.textAlign = 'center'; k.font = '800 52px Inter, system-ui, sans-serif'; k.fillText(text, 540, 1005);
      if (sub) { k.font = '600 30px Inter, system-ui, sans-serif'; k.fillStyle = '#5b4562'; k.fillText(sub, 540, 1050); }
    };
    const D = 75, L = 108, A = D + L, B = A + 95, F = B + 105, Z = F + 60;
    let at = 0, shown = -1;
    window.total = Z;
    window.frame = i => {
      if (i < D) {
        const want = Math.min(segs.length, Math.ceil((i + 1) / (D - 14) * segs.length));
        for (; at < want; at++) { const [col, w, x1, y1, x2, y2] = segs[at]; pen.strokeStyle = col; pen.lineWidth = w; pen.beginPath(); pen.moveTo(x1, y1); pen.lineTo(x2, y2 + .01); pen.stroke(); }
        const t = read(); base('Draw anything.'); cells((x, y) => t.subarray((y * 32 + x) * 4, (y * 32 + x) * 4 + 4), 116, 56, 848, true);
      } else if (i < A) {
        const s = Math.min(run.snaps.length - 1, Math.floor((i - D) / L * run.snaps.length));
        if (s !== shown) { shown = s; load(run.snaps[s]); e.live_step(100); } else e.live_step(1);
        base('A tiny AI in the tab learns it.', `Practice round ${(s * 40).toLocaleString('en')} of 1,200`); cells(liveCell, 116, 56, 848);
      } else if (i < B) {
        if (i === A) load(run.code); else if (i > A + 14) e.live_step(1);
        base('Now it grows from one cell.'); cells(liveCell, 116, 56, 848);
      } else if (i < F) {
        const j = i - B, n = 9; e.live_step(j > 13 ? 1 : 0);
        if (j < n) for (let q = 0; q < 12; q++) { const f = (j + q / 12) / n; for (let r = 0; r < 9; r++) e.live_wound(23 - 9 * f + r * 2.2, 2 + 28 * f, 2.2); }
        base('Cut it, and it heals.'); cells(liveCell, 116, 56, 848);
        if (j < n + 5) { const f = Math.min(1, (j + 1) / n), g = Math.max(0, (j - 5) / n); k.strokeStyle = '#d92560'; k.lineWidth = 12; k.lineCap = 'round'; k.beginPath(); k.moveTo(116 + 26.5 * (21 - 9 * g), 56 + 26.5 * (1 + 30 * g)); k.lineTo(116 + 26.5 * (21 - 9 * f), 56 + 26.5 * (1 + 30 * f)); k.stroke(); }
      } else {
        if (i === F) { load(run.star); } e.live_step(2);
        k.fillStyle = '#b9e3dc'; k.fillRect(0, 0, 1080, 1080); cells(liveCell, 240, 60, 600);
        k.drawImage(logo, 540 - 390, 690, 780, 134);
        k.fillStyle = '#2a1430'; k.textAlign = 'center'; k.font = '800 46px Inter, system-ui, sans-serif'; k.fillText('One HTML file. No server. Open source.', 540, 930);
      }
      return c.toDataURL('image/jpeg', .93);
    };
    window.card = () => {
      c.width = 1200; c.height = 630; k.fillStyle = '#b9e3dc'; k.fillRect(0, 0, 1200, 630);
      load(run.star); e.live_step(150); cells(liveCell, 610, 25, 580);
      k.drawImage(logo, 14, 90, 400, 69); k.fillStyle = '#2a1430'; k.textAlign = 'left'; k.font = '800 58px Inter, system-ui, sans-serif';
      ['Draw something.', 'It comes alive.'].forEach((t, i) => k.fillText(t, 58, 275 + i * 68));
      k.font = '600 30px Inter, system-ui, sans-serif'; ['A tiny AI learns to grow it', 'from one cell. Cut it, it heals.'].forEach((t, i) => k.fillText(t, 60, 430 + i * 42));
      return c.toDataURL('image/png');
    };
  }, { wasm: fs.readFileSync(root + '/build/engine.wasm').toString('base64'), run, mark });
  const n = await p.evaluate(() => total), save = (f, d) => fs.writeFileSync(path.join(out, f), Buffer.from(d.split(',')[1], 'base64'));
  for (let i = 0; i < n; i++) save(`f${String(i).padStart(4, '0')}.jpg`, await p.evaluate(i => frame(i), i));
  save('card.png', await p.evaluate(() => card()));
  console.log(n, 'frames'); await b.close();
})();
