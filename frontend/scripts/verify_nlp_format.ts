/** Node smoke test for the Screen-2 delta formatter.
 *
 * Run with `npm run verify:nlp-format`.  The formatter is pure, so this
 * keeps the null-baseline branch covered without adding a browser harness.
 */
import assert from 'node:assert/strict';

import {
  MISSING_BASELINE_TOOLTIP,
  countStylometrySpeakers,
  entityTopPercent,
  formatDelta,
  viewportLens,
} from '../src/components/nlpFormat';

assert.equal(formatDelta(null), 'Δ —');
assert.equal(formatDelta(undefined), 'Δ —');
assert.equal(formatDelta(Number.NaN), 'Δ —');
assert.equal(formatDelta(0), 'Δ +0.00');
assert.equal(formatDelta(-0), 'Δ +0.00');
assert.equal(formatDelta(0.5), 'Δ +0.50');
assert.equal(formatDelta(-0.5), 'Δ -0.50');
assert.equal(formatDelta(0.001), 'Δ +0.001');
assert.equal(formatDelta(-0.001), 'Δ -0.001');
assert.equal(MISSING_BASELINE_TOOLTIP, 'No speaker baseline available');

assert.equal(countStylometrySpeakers([
  {
    values: [
      { speaker_id: 'a', display_name: 'A' },
      { speaker_id: 'b', display_name: 'B' },
    ],
  },
  {
    values: [
      { speaker_id: 'a', display_name: 'A' },
    ],
  },
]), 2);

assert.equal(entityTopPercent(0, 1000), 0);
assert.equal(entityTopPercent(500, 1000), 50);
assert.equal(entityTopPercent(1000, 1000), 99);
assert.deepEqual(viewportLens(0, 1000, 100), { top: 0, height: 10 });
assert.deepEqual(viewportLens(450, 1000, 100), { top: 45, height: 10 });
assert.equal(viewportLens(950, 1000, 100).top, 90);

console.log('NLP format and minimap geometry checks passed.');
