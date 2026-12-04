/** Shared APOPSIS atoms used by the live view and the log overview.
 *
 * Keeping these here means the two surfaces use the same score colours,
 * em-dash formatting and aspect vocabulary; neither owns a private copy. */

/** Dark is the studio default; the proof's light stamp swaps the validated
 *  light steps. The blue/orange pair is categorical slots 1–2. */
export const APOPSIS_PANEL_CSS = `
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

export const ASPECT_CLASS: Record<string, string> = {
  incorrect: 'border-rose-500/40 bg-rose-500/10 text-rose-300',
  irrelevant: 'border-amber-500/40 bg-amber-500/10 text-amber-300',
  insufficient: 'border-sky-500/40 bg-sky-500/10 text-sky-300',
};

/** The aspect tags an observer may use; `reframe` is an annotation, not a
 *  vote aspect, and is rendered separately. */
export const ASPECTS = ['incorrect', 'irrelevant', 'insufficient'] as const;

export function AspectTag({
  aspect,
}: {
  aspect: string | null | undefined;
}) {
  if (!aspect) return null;
  return (
    <span
      data-apopsis-aspect={aspect}
      className={`rounded-full border px-1.5 py-0.5 text-[9px] font-mono ${
        ASPECT_CLASS[aspect] ?? 'border-slate-600 bg-slate-900 text-slate-300'
      }`}
    >
      {aspect}
    </span>
  );
}

/** Who supplied a score: remote, local engine, or the local analysis layer. */
export function scoreClass(
  scoreSource: string | null | undefined,
): string {
  if (scoreSource === 'remote') return 'text-emerald-300';
  if (scoreSource === 'local') return 'text-fuchsia-300';
  if (scoreSource === 'analysis') return 'text-slate-400';
  return 'text-slate-500';
}
