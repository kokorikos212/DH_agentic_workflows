import assert from 'node:assert/strict';
import { leafPlacement, LEAF_WIDTH } from '../src/components/canvasLeaf';

const rect = (left: number, top: number, width = 200, height = 100) =>
  ({ left, top, width, height });

// Prefers the node's right side.
assert.deepEqual(
  leafPlacement(rect(100, 100), 1600, 1000),
  { left: 316, top: 100, maxHeight: 884 },
);

// Falls back to the left when the right side would cross the margin.
assert.deepEqual(
  leafPlacement(rect(1200, 100), 1600, 1000),
  { left: 804, top: 100, maxHeight: 884 },
);

// Clamps the top so the compact leaf fits, and narrows maxHeight with it.
assert.deepEqual(
  leafPlacement(rect(100, 950), 1600, 1000),
  { left: 316, top: 604, maxHeight: 380 },
);

// Never leaves the content box on a narrow canvas.
const narrow = leafPlacement(rect(0, 100, 100, 100), 400, 1000);
assert.equal(narrow.left, 16);
assert.equal(narrow.left + LEAF_WIDTH <= 400, true);

console.log('leaf placement ok');
