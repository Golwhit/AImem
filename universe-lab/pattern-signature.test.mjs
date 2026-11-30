import test from 'node:test';
import assert from 'node:assert/strict';
import { groupSignature } from './pattern-signature.js';

test('reordered members with the same bits and bonds share one signature', () => {
  // Second graph is the first with ids relabelled: 1→0, 2→1, 0→2.
  const first = groupSignature([0, 1, 2], [1, 0, 1], [{ quark: 1, partner: 2, outcome: 'outgoing' }]);
  const second = groupSignature([0, 1, 2], [0, 1, 1], [{ quark: 0, partner: 1, outcome: 'outgoing' }]);
  assert.equal(first, second);
});

test('different bond directions or bits give different signatures', () => {
  const outgoing = groupSignature([0, 1, 2], [0, 1, 1], [{ quark: 0, partner: 1, outcome: 'outgoing' }]);
  const incoming = groupSignature([0, 1, 2], [0, 1, 1], [{ quark: 0, partner: 1, outcome: 'incoming' }]);
  const otherBits = groupSignature([0, 1, 2], [1, 1, 0], [{ quark: 0, partner: 1, outcome: 'outgoing' }]);
  assert.notEqual(outgoing, incoming);
  assert.notEqual(outgoing, otherBits);
});

test('both-way bonds are one pattern regardless of which member is recorded first', () => {
  const a = groupSignature([0, 1], [0, 0], [{ quark: 0, partner: 1, outcome: 'both' }]);
  const b = groupSignature([0, 1], [0, 0], [{ quark: 1, partner: 0, outcome: 'both' }]);
  assert.equal(a, b);
});
