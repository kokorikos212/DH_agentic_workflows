/** Pure formatting helpers shared by the Screen-2 NLP workbench.
 *
 * Keeping the null-baseline branch here (instead of inline in JSX) makes the
 * distinction testable: a missing baseline is `Δ —`, never a zero delta.
 */

export type DeltaValue = number | null | undefined;

/** Format a stylometry delta for the matrix.
 *
 * - `null` / `undefined` / non-finite -> `Δ —`
 * - exact numeric zero -> `Δ +0.00`
 * - other values -> `Δ +1.23` or `Δ -1.23`
 */
export function formatDelta(value: DeltaValue): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return 'Δ —';
  }
  if (value === 0) {
    return 'Δ +0.00';
  }
  // A tiny non-zero delta must not round into the literal +0.00 reserved
  // for a genuine zero; keep enough precision to show the deviation.
  if (Math.abs(value) < 0.01) {
    const tiny = Math.abs(value)
      .toFixed(4)
      .replace(/0+$/, '')
      .replace(/\.$/, '');
    return `Δ ${value > 0 ? '+' : '-'}${tiny}`;
  }
  return `Δ ${value > 0 ? '+' : ''}${value.toFixed(2)}`;
}

/** Tooltip used when a speaker has no indexed stylometry baseline. */
export const MISSING_BASELINE_TOOLTIP = 'No speaker baseline available';

/** Normalize a character offset to the minimap's 0–99% track. */
export function entityTopPercent(offset: number, transcriptLength: number): number {
  if (!Number.isFinite(offset) || !Number.isFinite(transcriptLength)
      || transcriptLength <= 0) {
    return 0;
  }
  return Math.max(0, Math.min(99, (offset / transcriptLength) * 100));
}

/** Viewport lens geometry for a scroll container, in track percentages. */
export function viewportLens(
  scrollTop: number,
  scrollHeight: number,
  clientHeight: number,
): { top: number; height: number } {
  const total = Math.max(scrollHeight, 1);
  const height = Math.min(100, Math.max(2, (clientHeight / total) * 100));
  const maxTop = 100 - height;
  const top = total <= clientHeight
    ? 0
    : Math.max(0, Math.min(maxTop, (scrollTop / total) * 100));
  return { top, height };
}

/** Count distinct speakers in a bundle's stylometry rows. */
export function countStylometrySpeakers(
  rows: Array<{ values: Array<{ speaker_id: string; display_name: string }> }>,
): number {
  const speakers = new Set<string>();
  for (const row of rows) {
    for (const value of row.values) {
      speakers.add(value.speaker_id || value.display_name);
    }
  }
  return speakers.size;
}
