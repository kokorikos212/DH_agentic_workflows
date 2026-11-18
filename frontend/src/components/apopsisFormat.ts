/** Score formatting shared by the Apopsis panel and the turn cards.
 *
 * A missing value is never zero: it renders as an em dash. A real 0.0 keeps
 * its decimal so it is visibly a measured value, not an absence. */

const EM_DASH = '—';

export function formatApopsisScore(value: number | null | undefined): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return EM_DASH;
  if (value === 0) return '0.0';
  return value.toFixed(2);
}

export function formatApopsisMean(value: number | null | undefined): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return EM_DASH;
  if (value === 0) return '0.0';
  return value.toFixed(3);
}

/** Mean over the numeric values only; a missing quality never becomes zero. */
export function meanOf(
  values: Array<number | null | undefined>
): number | null {
  const present = values.filter(
    (value): value is number => (
      typeof value === 'number' && Number.isFinite(value)));
  if (present.length === 0) return null;
  return present.reduce((sum, value) => sum + value, 0) / present.length;
}
