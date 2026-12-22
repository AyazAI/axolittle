// Packs everything into one HTML file. No bundler, no dependencies.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
const root = new URL('../', import.meta.url), read = f => readFileSync(new URL(f, root), 'utf8');
const plain = f => read(f).replace(/^import .*$/gm, '').replace(/^export /gm, '').replace('/* global WASM, STEM, ZOO, WORKER_SRC */', '');

const workerSrc = plain('src/codec.js') + plain('src/worker.js') + `
let run;
onmessage = async m => {
  if (m.data.wasm) { run = dish(self, m.data.wasm, m.data.id); return; }
  (await run)(m.data);
};`;
const stem = JSON.parse(read('data/stem.json'));
const js = `const WASM=${JSON.stringify(readFileSync(new URL('build/engine.wasm', root)).toString('base64'))};
const STEM=${JSON.stringify(Buffer.from(new Float32Array([...stem.w, ...stem.v]).buffer).toString('base64'))};
const ZOO=${JSON.stringify(JSON.parse(read('data/zoo.json')))};
const WORKER_SRC=${JSON.stringify(workerSrc)};
(() => {${plain('src/codec.js')}${plain('src/learner.js')}${plain('src/app.js')}})();`.replace(/<\/script/g, '<\\/script');

// The name, spelled in cells.
const font = { a: ['', '', '.##.', '...#', '.###', '#..#', '.###'], x: ['', '', '#..#', '#..#', '.##.', '#..#', '#..#'], o: ['', '', '.##.', '#..#', '#..#', '#..#', '.##.'], l: ['#', '#', '#', '#', '#', '#', '#'], i: ['#', '', '#', '#', '#', '#', '#'], t: ['.#.', '.#.', '###', '.#.', '.#.', '.#.', '.##'], e: ['', '', '.##.', '#..#', '####', '#...', '.###'] };
let x = 0, dots = '';
for (const ch of 'axolittle') {
  font[ch].forEach((row, y) => [...row].forEach((c, i) => { if (c === '#') dots += `<circle cx="${x + i + .5}" cy="${y + .5}" r=".47"/>`; }));
  x += Math.max(...font[ch].map(r => r.length)) + 1;
}
const svg = `<svg viewBox="0 0 ${x - 1} 7" fill="#d92560" aria-hidden="true">${dots}</svg>`;

const page = read('src/index.html').replace('/*CSS*/', () => read('src/style.css')).replace('<!--MARK-->', () => svg).replace('/*JS*/', () => js);
writeFileSync(new URL('index.html', root), page);
console.log(`index.html ${(page.length / 1024).toFixed(1)} KB`);
