import { formatApopsisScore } from './apopsisFormat';

export interface ApopsisChartRow {
  index: number;
  label: string;
  acceptance?: number | null;
  quality?: number | null;
}

const WIDTH = 720;
const HEIGHT = 236;
const LEFT = 46;
const RIGHT = 14;
const TOP = 26;
const BOTTOM = 44;
const TICKS = [0, 0.25, 0.5, 0.75, 1];

/** A 4px rounded top on a bar anchored to the baseline (square foot). */
function barPath(
  x: number, top: number, width: number, height: number
): string {
  if (height <= 0) return '';
  const radius = Math.min(4, width / 2, height);
  return [
    `M${x},${top + height}`,
    `L${x},${top + radius}`,
    `Q${x},${top} ${x + radius},${top}`,
    `L${x + width - radius},${top}`,
    `Q${x + width},${top} ${x + width},${top + radius}`,
    `L${x + width},${top + height}`,
    'Z',
  ].join(' ');
}

/** Grouped per-turn acceptance/quality bars.
 *
 * Two categorical series from the validated palette (blue/orange, slots 1–2),
 * direct labels on every bar, a legend, and no bar at all for a missing value;
 * a real zero keeps its label. The panel's table is the exact accessible view.
 * Text never wears the series colour. */
export default function ApopsisScoreChart({
  rows,
}: {
  rows: ApopsisChartRow[];
}) {
  const hasAny = rows.some(row => (
    typeof row.acceptance === 'number'
    || typeof row.quality === 'number'));
  if (rows.length === 0 || !hasAny) {
    return (
      <div
        id="apopsis-chart-empty"
        className="rounded-lg border border-dashed p-3 text-[10px]"
        style={{ borderColor: 'var(--ap-border)', color: 'var(--ap-muted)' }}
      >
        No scores returned — no bars are drawn.
      </div>
    );
  }
  const plotWidth = WIDTH - LEFT - RIGHT;
  const plotHeight = HEIGHT - TOP - BOTTOM;
  const baseline = TOP + plotHeight;
  const groupWidth = plotWidth / rows.length;
  const barWidth = Math.min(22, Math.max(10, (groupWidth - 18) / 2));
  const valueY = (value: number) => (
    TOP + plotHeight * (1 - Math.min(1, Math.max(0, value)))
  );

  return (
    <div data-apopsis-chart="true">
      <div
        className="mb-1 flex items-center gap-3 text-[9px] font-mono"
        style={{ color: 'var(--ap-text-2)' }}
      >
        <span className="flex items-center gap-1">
          <span
            className="h-2 w-2 rounded-sm"
            style={{ background: 'var(--ap-acceptance)' }}
          />
          Acceptance
        </span>
        <span className="flex items-center gap-1">
          <span
            className="h-2 w-2 rounded-sm"
            style={{ background: 'var(--ap-quality)' }}
          />
          Quality
        </span>
      </div>
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        className="w-full"
        role="img"
        aria-label="Per-turn Apopsis acceptance and quality scores"
      >
        {TICKS.map(tick => (
          <g key={tick}>
            <line
              x1={LEFT}
              x2={WIDTH - RIGHT}
              y1={valueY(tick)}
              y2={valueY(tick)}
              strokeWidth={1}
              style={{ stroke: 'var(--ap-grid)' }}
            />
            <text
              x={LEFT - 6}
              y={valueY(tick) + 3}
              textAnchor="end"
              fontSize={8}
              style={{ fill: 'var(--ap-muted)' }}
            >
              {tick.toFixed(2)}
            </text>
          </g>
        ))}
        {rows.map((row, position) => {
          const center = LEFT + groupWidth * (position + 0.5);
          const acceptanceX = center - barWidth - 1;
          const qualityX = center + 1;
          const acceptanceY = typeof row.acceptance === 'number'
            ? valueY(row.acceptance) : baseline;
          const qualityY = typeof row.quality === 'number'
            ? valueY(row.quality) : baseline;
          const acceptanceH = baseline - acceptanceY;
          const qualityH = baseline - qualityY;
          return (
            <g key={row.index}>
              {acceptanceH > 0 && (
                <path
                  data-apopsis-bar="acceptance"
                  data-turn={row.index}
                  d={barPath(
                    acceptanceX, acceptanceY, barWidth, acceptanceH)}
                  style={{ fill: 'var(--ap-acceptance)' }}
                >
                  <title>
                    {`Turn ${row.index} ${row.label} — acceptance `
                      + formatApopsisScore(row.acceptance)}
                  </title>
                </path>
              )}
              <text
                data-apopsis-bar-label="acceptance"
                data-turn={row.index}
                x={acceptanceX + barWidth / 2}
                y={acceptanceY - 4}
                textAnchor="middle"
                fontSize={8}
                style={{ fill: 'var(--ap-text-2)' }}
              >
                {formatApopsisScore(row.acceptance)}
              </text>
              {qualityH > 0 && (
                <path
                  data-apopsis-bar="quality"
                  data-turn={row.index}
                  d={barPath(qualityX, qualityY, barWidth, qualityH)}
                  style={{ fill: 'var(--ap-quality)' }}
                >
                  <title>
                    {`Turn ${row.index} ${row.label} — quality `
                      + formatApopsisScore(row.quality)}
                  </title>
                </path>
              )}
              <text
                data-apopsis-bar-label="quality"
                data-turn={row.index}
                x={qualityX + barWidth / 2}
                y={qualityY - 4}
                textAnchor="middle"
                fontSize={8}
                style={{ fill: 'var(--ap-text-2)' }}
              >
                {formatApopsisScore(row.quality)}
              </text>
              <text
                x={center}
                y={HEIGHT - 24}
                textAnchor="middle"
                fontSize={9}
                style={{ fill: 'var(--ap-text-2)' }}
              >
                Turn {row.index}
              </text>
              <text
                x={center}
                y={HEIGHT - 10}
                textAnchor="middle"
                fontSize={8}
                style={{ fill: 'var(--ap-muted)' }}
              >
                {row.label}
              </text>
            </g>
          );
        })}
        <line
          x1={LEFT}
          x2={WIDTH - RIGHT}
          y1={baseline}
          y2={baseline}
          strokeWidth={1}
          style={{ stroke: 'var(--ap-axis)' }}
        />
      </svg>
    </div>
  );
}
