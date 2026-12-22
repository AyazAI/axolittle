import test from 'node:test';
import assert from 'node:assert/strict';
import { NP, encode, decode, quantize } from '../src/codec.js';

const w = Float32Array.from({ length: NP }, (_, i) => Math.sin(i * 12.9898) * (i % 7) * 0.2);

test('a link gives back exactly the weights the creature was running', () => {
  const g = decode(encode(w, [3, 29]));
  assert.deepEqual(g.seed, [3, 29]);
  assert.deepEqual(g.w, quantize(w).w);
});
test('links stay under 4,096 characters', () => assert.ok(encode(w).length < 4096));
test('damaged links are refused', () => {
  const t = encode(w);
  assert.equal(decode(t.slice(0, -1)), null);
  assert.equal(decode('!' + t.slice(1)), null);
  assert.equal(decode(undefined), null);
});
