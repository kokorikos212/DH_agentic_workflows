import { useState } from 'react';
import type { ReactNode } from 'react';
import {
  AlertCircle,
  Check,
  Copy,
  RefreshCw,
} from 'lucide-react';

import {
  api,
  type DeliberationApopsisArtifacts,
  type DeliberationApopsisRead,
  type DeliberationTurnRecord,
} from '../api';
import ApopsisScoreChart, {
  type ApopsisChartRow,
} from './ApopsisScoreChart';
import {
  formatApopsisMean,
  formatApopsisScore,
  meanOf,
} from './apopsisFormat';

export interface DeliberationApopsisPanelProps {
  user: string;
  project: string;
  runDir: string;
  /** The committed turns, so scores join by `turn_index` and label the chart. */
  turns: DeliberationTurnRecord[];
  /** `null` while the first read is in flight. */
  read: DeliberationApopsisRead | null;
  onReload?: () => void;
}

type StatusKey = 'loading' | 'not-submitted' | 'submitted' | 'partial'
  | 'scored' | 'unavailable';

const STATUS_LABEL: Record<StatusKey, string> = {
  loading: 'Loading',
  'not-submitted': 'Not submitted',
  submitted: 'Submitted',
  partial: 'Partial',
  scored: 'Scored',
  unavailable: 'Unavailable',
};

const STATUS_TOKEN: Record<StatusKey, string> = {
  loading: 'neutral',
  'not-submitted': 'neutral',
  submitted: 'info',
  partial: 'warn',
  scored: 'good',
  unavailable: 'bad',
};

const ARTIFACTS: Array<{
  key: keyof DeliberationApopsisArtifacts;
  file: string;
  label: string;
}> = [
  { key: 'payload', file: 'apopsis_payload.json', label: 'payload' },
  { key: 'scores', file: 'scores.json', label: 'scores' },
  { key: 'metrics', file: 'conversation_metrics.ttl', label: 'metrics' },
  { key: 'receipt', file: 'apopsis_receipt.json', label: 'receipt' },
];

/** Dark is the studio default; the proof's light stamp swaps the validated
 *  light steps. The blue/orange pair is categorical slots 1–2. */
const PANEL_CSS = `
.apopsis-panel {
  --ap-surface: #0f172a;
  --ap-surface-2: #020617;
  --ap-text: #f1f5f9;
  --ap-text-2: #94a3b8;
  --ap-muted: #64748b;
  --ap-border: #1e293b;
  --ap-grid: #334155;
  --ap-axis: #475569;
  --ap-acceptance: #3987e5;
  --ap-quality: #d95926;
  --ap-good: #34d399;
  --ap-good-bg: rgba(16,185,129,.12);
  --ap-good-border: rgba(16,185,129,.38);
  --ap-info: #7dd3fc;
  --ap-info-bg: rgba(56,189,248,.12);
  --ap-info-border: rgba(56,189,248,.38);
  --ap-warn: #fbbf24;
  --ap-warn-bg: rgba(245,158,11,.12);
  --ap-warn-border: rgba(245,158,11,.38);
  --ap-bad: #fda4af;
  --ap-bad-bg: rgba(244,63,94,.12);
  --ap-bad-border: rgba(244,63,94,.38);
  --ap-neutral: #cbd5e1;
  --ap-neutral-bg: rgba(100,116,139,.12);
  --ap-neutral-border: rgba(100,116,139,.38);
  color-scheme: dark;
}
[data-theme="light"] .apopsis-panel {
  --ap-surface: #fcfcfb;
  --ap-surface-2: #f4f4f1;
  --ap-text: #0b0b0b;
  --ap-text-2: #52514e;
  --ap-muted: #898781;
  --ap-border: #e1e0d9;
  --ap-grid: #e1e0d9;
  --ap-axis: #c3c2b7;
  --ap-acceptance: #2a78d6;
  --ap-quality: #eb6834;
  --ap-good: #087443;
  --ap-good-bg: rgba(12,163,12,.10);
  --ap-good-border: rgba(12,163,12,.32);
  --ap-info: #1c5cab;
  --ap-info-bg: rgba(42,120,214,.10);
  --ap-info-border: rgba(42,120,214,.32);
  --ap-warn: #8a5a00;
  --ap-warn-bg: rgba(250,178,25,.16);
  --ap-warn-border: rgba(250,178,25,.45);
  --ap-bad: #a11d1d;
  --ap-bad-bg: rgba(208,59,59,.10);
  --ap-bad-border: rgba(208,59,59,.32);
  --ap-neutral: #52514e;
  --ap-neutral-bg: rgba(137,135,129,.12);
  --ap-neutral-border: rgba(137,135,129,.38);
  color-scheme: light;
}
`;

function statusStyle(key: StatusKey) {
  const token = STATUS_TOKEN[key];
  return {
    color: `var(--ap-${token})`,
    background: `var(--ap-${token}-bg)`,
    borderColor: `var(--ap-${token}-border)`,
  };
}

function Kpi({
  label,
  id,
  number = false,
  children,
}: {
  label: string;
  id: string;
  number?: boolean;
  children: ReactNode;
}) {
  return (
    <div
      className="rounded-lg border p-2"
      style={{
        borderColor: 'var(--ap-border)',
        background: 'var(--ap-surface-2)',
      }}
    >
      <span
        className="block text-[9px] font-mono uppercase tracking-wider"
        style={{ color: 'var(--ap-muted)' }}
      >
        {label}
      </span>
      <span
        id={id}
        data-apopsis-number={number ? 'true' : undefined}
        className="mt-0.5 block truncate text-xs font-semibold"
        style={{ color: 'var(--ap-text)' }}
      >
        {children}
      </span>
    </div>
  );
}

function ArtifactLinks({
  user,
  project,
  runDir,
  artifacts,
}: {
  user: string;
  project: string;
  runDir: string;
  artifacts: DeliberationApopsisArtifacts;
}) {
  const base = `Verse/02.research_vault/${runDir.replace(/^\/+/, '')}`;
  return (
    <div
      id="apopsis-artifacts"
      className="mt-2 flex flex-wrap items-center gap-2 text-[9px] font-mono"
      style={{ color: 'var(--ap-muted)' }}
    >
      <span className="uppercase tracking-wider">Artifacts</span>
      {ARTIFACTS.map(entry => {
        const exists = artifacts[entry.key];
        if (!exists) {
          return (
            <span
              key={entry.key}
              data-apopsis-artifact={entry.key}
              data-exists="false"
              className="rounded-full border px-2 py-0.5 opacity-70"
              style={{
                borderColor: 'var(--ap-border)',
                color: 'var(--ap-muted)',
              }}
            >
              {entry.label} · missing
            </span>
          );
        }
        return (
          <a
            key={entry.key}
            data-apopsis-artifact={entry.key}
            data-exists="true"
            href={api.downloadUrl(
              user, project, `${base}/${entry.file}`)}
            target="_blank"
            rel="noreferrer"
            className="rounded-full border px-2 py-0.5 underline decoration-dotted underline-offset-2"
            style={{
              borderColor: 'var(--ap-info-border)',
              color: 'var(--ap-info)',
            }}
          >
            {entry.label}
          </a>
        );
      })}
    </div>
  );
}

/** The Apopsis round-trip status, scores and artifacts for one run.
 *
 * Presentational: the monitor owns the read so the same scores can also join
 * the turn cards. A missing receipt is "Not submitted" with no numbers; a
 * missing score is an em dash, never zero; a partial receipt is visibly not
 * scored. Credentials never enter this component: the receipt type omits
 * `base_url` and the panel renders only ids, transport and scores. */
export default function DeliberationApopsisPanel({
  user,
  project,
  runDir,
  turns,
  read,
  onReload,
}: DeliberationApopsisPanelProps) {
  const [copied, setCopied] = useState(false);
  const ok = read?.state === 'ok' ? read : null;
  const receipt = ok?.receipt ?? null;
  const scores = ok?.scores ?? null;
  const artifacts: DeliberationApopsisArtifacts = (
    read?.state === 'absent' || read?.state === 'ok'
  )
    ? read.artifacts
    : { receipt: false, payload: false, scores: false, metrics: false };
  const statusKey: StatusKey = !read
    ? 'loading'
    : read.state === 'absent'
      ? 'not-submitted'
      : read.state === 'error'
        ? 'unavailable'
        : receipt?.status === 'scored'
          ? 'scored'
          : receipt?.status === 'partial'
            ? 'partial'
            : 'submitted';

  const sortedTurns = [...turns].sort(
    (a, b) => a.turn.index - b.turn.index);
  const scoreByTurn = new Map(
    (scores?.scores ?? []).map(score => [score.turn_index, score]));
  const rows: ApopsisChartRow[] = sortedTurns.length > 0
    ? sortedTurns.map(record => {
        const score = scoreByTurn.get(record.turn.index);
        return {
          index: record.turn.index,
          label: record.turn.label,
          acceptance: score?.acceptance,
          quality: score?.quality,
        };
      })
    : (scores?.scores ?? [])
        .slice()
        .sort((a, b) => a.turn_index - b.turn_index)
        .map(score => ({
          index: score.turn_index,
          label: `Turn ${score.turn_index}`,
          acceptance: score.acceptance,
          quality: score.quality,
        }));

  const positionIndices = Object.keys(receipt?.positions ?? {})
    .map(Number)
    .filter(Number.isFinite);
  const indexMax = Math.max(
    0,
    ...rows.map(row => row.index),
    ...positionIndices,
    ...(scores?.scores.map(score => score.turn_index) ?? []),
  );
  const total = Math.max(rows.length, indexMax);
  const acceptanceMean = meanOf(
    (scores?.scores ?? []).map(score => score.acceptance));
  const qualityMean = meanOf(
    (scores?.scores ?? []).map(score => score.quality));
  const scoredTurns = scores
    ? `${scores.scores.length} / ${total}`
    : `— / ${total}`;
  const unmatched = scores ? String(scores.unmatched.length) : '—';

  const warnings = [...(receipt?.warnings ?? [])];
  if (statusKey === 'partial') {
    warnings.unshift(
      'Partial submission — not a scored import; some positions may be '
      + 'missing.');
  }
  if (ok && receipt?.status === 'scored' && !scores) {
    warnings.push('scores.json is missing — scores are unavailable.');
  }
  if (ok && receipt?.status === 'submitted' && scores) {
    warnings.push(
      'scores.json exists but the receipt is not scored.');
  }

  const copyImportId = async () => {
    if (!receipt?.import_id) return;
    try {
      await navigator.clipboard.writeText(receipt.import_id);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  };

  return (
    <section
      id="deliberation-apopsis-panel"
      data-apopsis-state={read?.state ?? 'loading'}
      data-apopsis-status={statusKey}
      className="apopsis-panel rounded-xl border p-3"
      style={{
        background: 'var(--ap-surface)',
        borderColor: 'var(--ap-border)',
        color: 'var(--ap-text)',
      }}
    >
      <style>{PANEL_CSS}</style>
      <header
        className="flex flex-wrap items-center gap-2 border-b pb-2"
        style={{ borderColor: 'var(--ap-border)' }}
      >
        <span
          className="text-[10px] font-mono uppercase tracking-wider"
          style={{ color: 'var(--ap-muted)' }}
        >
          Apopsis round-trip
        </span>
        <span
          id="apopsis-status"
          data-apopsis-status={statusKey}
          className="rounded-full border px-2 py-0.5 text-[10px] font-mono"
          style={statusStyle(statusKey)}
        >
          {STATUS_LABEL[statusKey]}
        </span>
        <div className="ml-auto flex items-center gap-1.5">
          {receipt?.import_id && (
            <button
              id="apopsis-import-copy"
              type="button"
              onClick={() => void copyImportId()}
              aria-label="Copy Apopsis import id"
              className="flex items-center gap-1 rounded-md border px-2 py-1 text-[9px] font-semibold"
              style={{
                borderColor: 'var(--ap-border)',
                color: 'var(--ap-text-2)',
              }}
            >
              {copied ? (
                <Check className="h-3 w-3" />
              ) : (
                <Copy className="h-3 w-3" />
              )}
              <span>{copied ? 'Copied' : 'Copy id'}</span>
            </button>
          )}
          {onReload && (
            <button
              id="apopsis-reload"
              type="button"
              onClick={onReload}
              aria-label="Reload Apopsis artifacts"
              className="flex items-center gap-1 rounded-md border px-2 py-1 text-[9px] font-semibold"
              style={{
                borderColor: 'var(--ap-border)',
                color: 'var(--ap-text-2)',
              }}
            >
              <RefreshCw className="h-3 w-3" />
              <span>Reload</span>
            </button>
          )}
        </div>
      </header>

      {read === null && (
        <p
          id="apopsis-loading"
          className="mt-2 text-[10px] font-mono"
          style={{ color: 'var(--ap-muted)' }}
        >
          Reading the Apopsis receipt and scores…
        </p>
      )}

      {read?.state === 'error' && (
        <p
          id="apopsis-error"
          role="alert"
          className="mt-2 flex items-start gap-1.5 text-[10px]"
          style={{ color: 'var(--ap-bad)' }}
        >
          <AlertCircle className="mt-0.5 h-3 w-3 shrink-0" />
          <span>{read.error}</span>
        </p>
      )}

      {read?.state === 'absent' && (
        <p
          className="mt-2 text-[10px]"
          style={{ color: 'var(--ap-text-2)' }}
        >
          No <code className="font-mono">apopsis_receipt.json</code> in this
          run folder. Run <code className="font-mono">apopsis_roundtrip.py</code>
          {' '}or the campaign with <code className="font-mono">--apopsis-base-url</code>
          {' '}to submit it.
        </p>
      )}

      {ok && (
        <>
          <div className="mt-2 grid grid-cols-2 gap-2 lg:grid-cols-3 xl:grid-cols-6">
            <Kpi label="Import id" id="apopsis-import-id">
              <code className="font-mono">
                {receipt?.import_id || '—'}
              </code>
            </Kpi>
            <Kpi label="Transport" id="apopsis-transport">
              {receipt?.transport || '—'}
            </Kpi>
            <Kpi label="Scored turns" id="apopsis-scored-turns" number>
              {scoredTurns}
            </Kpi>
            <Kpi label="Acceptance" id="apopsis-acceptance-mean" number>
              {formatApopsisMean(acceptanceMean)}
            </Kpi>
            <Kpi label="Quality" id="apopsis-quality-mean" number>
              {formatApopsisMean(qualityMean)}
            </Kpi>
            <Kpi label="Unmatched" id="apopsis-unmatched" number>
              {unmatched}
            </Kpi>
          </div>

          {warnings.length > 0 && (
            <div className="mt-2 space-y-1">
              {warnings.map(warning => (
                <p
                  key={warning}
                  data-apopsis-warning="true"
                  className="flex items-start gap-1.5 text-[10px]"
                  style={{ color: 'var(--ap-warn)' }}
                >
                  <AlertCircle className="mt-0.5 h-3 w-3 shrink-0" />
                  <span>{warning}</span>
                </p>
              ))}
            </div>
          )}

          <div
            className="mt-2 rounded-lg border p-2"
            style={{
              borderColor: 'var(--ap-border)',
              background: 'var(--ap-surface-2)',
            }}
          >
            <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
              <span
                className="text-[10px] font-mono uppercase tracking-wider"
                style={{ color: 'var(--ap-muted)' }}
              >
                Per-turn Apopsis scores
              </span>
              <span
                className="text-[9px] font-mono"
                style={{ color: 'var(--ap-muted)' }}
              >
                Bars start at zero; labels carry the values.
              </span>
            </div>
            <ApopsisScoreChart rows={rows} />
            {rows.length === 0 ? (
              <p
                id="apopsis-no-rows"
                className="mt-2 text-[10px]"
                style={{ color: 'var(--ap-muted)' }}
              >
                No committed turns to join.
              </p>
            ) : (
              <div className="mt-2 overflow-x-auto">
                <table
                  id="apopsis-score-table"
                  className="w-full text-left text-[10px] font-mono"
                >
                  <thead>
                    <tr style={{ color: 'var(--ap-muted)' }}>
                      <th className="py-1 pr-3 font-normal">Turn</th>
                      <th className="py-1 pr-3 font-normal">Speaker</th>
                      <th className="py-1 pr-3 font-normal">Acceptance</th>
                      <th className="py-1 font-normal">Quality</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map(row => (
                      <tr
                        key={row.index}
                        style={{ borderTop: '1px solid var(--ap-border)' }}
                      >
                        <td className="py-1 pr-3" style={{ color: 'var(--ap-text)' }}>
                          {row.index}
                        </td>
                        <td
                          className="py-1 pr-3"
                          style={{ color: 'var(--ap-text-2)' }}
                        >
                          {row.label}
                        </td>
                        <td
                          className="py-1 pr-3"
                          data-apopsis-cell="acceptance"
                          data-turn={row.index}
                          style={{ color: 'var(--ap-text)' }}
                        >
                          {formatApopsisScore(row.acceptance)}
                        </td>
                        <td
                          className="py-1"
                          data-apopsis-cell="quality"
                          data-turn={row.index}
                          style={{ color: 'var(--ap-text)' }}
                        >
                          {formatApopsisScore(row.quality)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {scores && scores.unmatched.length > 0 && (
            <div
              id="apopsis-unmatched-list"
              className="mt-2 rounded-lg border p-2"
              style={{ borderColor: 'var(--ap-warn-border)' }}
            >
              <span
                className="text-[10px] font-mono uppercase tracking-wider"
                style={{ color: 'var(--ap-warn)' }}
              >
                Unmatched scores ({scores.unmatched.length})
              </span>
              <ul
                className="mt-1 space-y-0.5 text-[10px] font-mono"
                style={{ color: 'var(--ap-text-2)' }}
              >
                {scores.unmatched.map((row, position) => (
                  <li
                    key={`${row.turn_index}-${position}`}
                    data-apopsis-unmatched-turn={row.turn_index}
                  >
                    Turn {row.turn_index} · acceptance{' '}
                    {formatApopsisScore(row.acceptance)} · quality{' '}
                    {formatApopsisScore(row.quality)}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </>
      )}

      {(read?.state === 'absent' || read?.state === 'ok') && (
        <ArtifactLinks
          user={user}
          project={project}
          runDir={runDir}
          artifacts={artifacts}
        />
      )}
    </section>
  );
}
