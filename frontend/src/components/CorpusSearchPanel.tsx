import React, { useEffect, useMemo, useState } from 'react';
import {
  ArrowRight,
  Brain,
  Calendar,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  ExternalLink,
  FileText,
  Filter,
  Layers,
  Loader2,
  RefreshCw,
  Search,
  User,
  X,
} from 'lucide-react';

import {
  api,
  type CorpusSearchFilters,
  type CorpusSearchHit,
  type CorpusSearchResponse,
  type CorpusSpeechDetail,
} from '../api';

interface CorpusSearchPanelProps {
  userId: string;
  projectId: string;
  onUseSpeech?: (text: string, label: string) => void;
  /** Open one selected speech in the gini_chat_analyst workbench. */
  onAnalyzeSpeech?: (hit: CorpusSearchHit) => void;
  /** Open the current results as one analyst working set. */
  onAnalyzeSpeeches?: (hits: CorpusSearchHit[]) => void;
}

function parseConcepts(raw: string): string[] {
  const parts = raw
    .replace(/\s+(?:and|or|και|ή)\s+/gi, ',')
    .split(/[,;]+/)
    .map(part => part.trim())
    .filter(Boolean);
  const seen = new Set<string>();
  return parts.filter(part => {
    const key = part.toLocaleLowerCase();
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function formatCount(value: number | undefined): string {
  if (value === undefined || Number.isNaN(value)) return '—';
  return value.toLocaleString();
}

function formatDate(value: string | undefined): string {
  if (!value) return '—';
  const date = new Date(`${value}T12:00:00`);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleDateString('en-GB', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
  });
}

function conceptTone(concept: string): string {
  const tones = [
    'border-cyan-500/40 bg-cyan-500/10 text-cyan-200',
    'border-amber-500/40 bg-amber-500/10 text-amber-200',
    'border-violet-500/40 bg-violet-500/10 text-violet-200',
    'border-emerald-500/40 bg-emerald-500/10 text-emerald-200',
    'border-rose-500/40 bg-rose-500/10 text-rose-200',
  ];
  let hash = 0;
  for (const char of concept.toLocaleLowerCase()) {
    hash = (hash * 31 + char.codePointAt(0)!) >>> 0;
  }
  return tones[hash % tones.length];
}

function HighlightedSnippet({
  text,
  highlights,
}: {
  text: string;
  highlights?: Array<{ start: number; end: number }>;
}) {
  if (!highlights?.length) return <>{text}</>;
  const ranges = highlights
    .filter(range => range.start >= 0 && range.end > range.start)
    .sort((a, b) => a.start - b.start);
  if (!ranges.length) return <>{text}</>;
  const parts: React.ReactNode[] = [];
  let cursor = 0;
  ranges.forEach((range, index) => {
    const start = Math.min(range.start, text.length);
    const end = Math.min(range.end, text.length);
    if (start > cursor) parts.push(text.slice(cursor, start));
    if (end > start) {
      parts.push(
        <mark
          key={`mark-${index}`}
          className="rounded bg-amber-300/25 px-0.5 text-amber-100"
        >
          {text.slice(start, end)}
        </mark>,
      );
    }
    cursor = Math.max(cursor, end);
  });
  if (cursor < text.length) parts.push(text.slice(cursor));
  return <>{parts}</>;
}

export default function CorpusSearchPanel({
  userId,
  projectId,
  onUseSpeech,
  onAnalyzeSpeech,
  onAnalyzeSpeeches,
}: CorpusSearchPanelProps) {
  const [input, setInput] = useState('');
  const [concepts, setConcepts] = useState<string[]>([]);
  const [mode, setMode] = useState<'all' | 'any'>('all');
  const [newConcept, setNewConcept] = useState('');
  const [filters, setFilters] = useState<CorpusSearchFilters>({
    include_presiding: false,
  });
  const [partyOptions, setPartyOptions] = useState<
    Array<{ id: string; label: string; count: number }>
  >([]);
  const [chamberOptions, setChamberOptions] = useState<
    Array<{ id: string; label: string; count: number }>
  >([]);
  const [showFilters, setShowFilters] = useState(false);
  const [results, setResults] = useState<CorpusSearchResponse | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [similarTo, setSimilarTo] = useState<CorpusSearchHit | null>(null);
  const [loading, setLoading] = useState(false);
  const [hasSearched, setHasSearched] = useState(false);
  const [error, setError] = useState('');
  const [copied, setCopied] = useState(false);
  const [detail, setDetail] = useState<CorpusSpeechDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState('');

  const selected = useMemo(() => {
    if (!results?.results?.length) return null;
    return (
      results.results.find(hit => hit.speech_id === selectedId) ??
      results.results[0]
    );
  }, [results, selectedId]);

  const detailTerms = useMemo(
    () => (results?.concepts ?? []).flatMap(concept => concept.terms ?? []),
    [results],
  );
  const detailTermsKey = detailTerms.join('|');

  useEffect(() => {
    if (!results?.results?.length) {
      setSelectedId(null);
      return;
    }
    if (!results.results.some(hit => hit.speech_id === selectedId)) {
      setSelectedId(results.results[0].speech_id);
    }
  }, [results, selectedId]);

  useEffect(() => {
    setDetail(null);
    setDetailError('');
    if (!selected) {
      setDetailLoading(false);
      return;
    }
    if (selected.full_text) {
      setDetailLoading(false);
      return;
    }
    let cancelled = false;
    setDetailLoading(true);
    api.searchSpeechDetail(
      userId, projectId, selected.speech_id, detailTerms)
      .then(response => {
        if (cancelled) return;
        if (response.ok) {
          setDetail(response);
        } else {
          setDetailError(response.error || 'Could not load the full speech.');
        }
      })
      .catch((reason: unknown) => {
        if (cancelled) return;
        setDetailError(
          reason instanceof Error ? reason.message : String(reason));
      })
      .finally(() => {
        if (!cancelled) setDetailLoading(false);
      });
    return () => {
      cancelled = true;
    };
    // selected is represented by its stable speech id; detail terms are
    // represented by a stable joined key.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected?.speech_id, userId, projectId, detailTermsKey]);

  useEffect(() => {
    let cancelled = false;
    api.searchFacets(userId, projectId)
      .then(response => {
        if (!cancelled && response.ok && response.facets?.parties) {
          setPartyOptions(response.facets.parties);
        }
        if (!cancelled && response.ok && response.facets?.chambers) {
          setChamberOptions(response.facets.chambers);
        }
      })
      .catch(() => {
        // The filter remains usable with “All parties”; a missing facet
        // endpoint must not make the search screen fail.
      });
    return () => {
      cancelled = true;
    };
  }, [userId, projectId]);

  async function runSearch(options: {
    nextConcepts?: string[];
    nextMode?: 'all' | 'any';
    nextFilters?: CorpusSearchFilters;
    nextSimilar?: CorpusSearchHit | null;
    nextQuery?: string;
  } = {}) {
    const query = (options.nextQuery ?? input).trim();
    const requested = options.nextConcepts ?? concepts;
    const effectiveConcepts = requested.length
      ? requested
      : (query ? [query] : []);
    const effectiveMode = options.nextMode ?? mode;
    const effectiveFilters = options.nextFilters ?? filters;
    const effectiveSimilar =
      options.nextSimilar === undefined ? similarTo : options.nextSimilar;
    if (!query && !effectiveConcepts.length) {
      setError('Enter a topic, a question or a passage to search.');
      return;
    }
    setLoading(true);
    setHasSearched(true);
    setError('');
    try {
      const response = await api.searchSpeeches({
        user_id: userId,
        project_id: projectId,
        query,
        concepts: effectiveConcepts,
        mode: effectiveMode,
        filters: effectiveFilters,
        limit: 20,
        ...(effectiveSimilar
          ? { similar_to: effectiveSimilar.speech_id }
          : {}),
      });
      if (!response.ok) {
        throw new Error(response.error || 'Search failed.');
      }
      setResults(response);
      if (response.facets?.parties) {
        setPartyOptions(response.facets.parties);
      }
      if (response.facets?.chambers) {
        setChamberOptions(response.facets.chambers);
      }
    } catch (reason: unknown) {
      setResults(null);
      setError(
        reason instanceof Error
          ? `Search failed: ${reason.message}`
          : `Search failed: ${String(reason)}`,
      );
    } finally {
      setLoading(false);
    }
  }

  function submitSearch(event: React.FormEvent) {
    event.preventDefault();
    const parsed = parseConcepts(input);
    const nextConcepts = parsed.length ? parsed : concepts;
    setConcepts(nextConcepts);
    void runSearch({
      nextConcepts,
      nextQuery: input,
      nextSimilar: null,
    });
  }

  function chooseMode(nextMode: 'all' | 'any') {
    setMode(nextMode);
    void runSearch({ nextMode });
  }

  function removeConcept(concept: string) {
    if (concepts.length <= 1) return;
    const next = concepts.filter(item => item !== concept);
    setConcepts(next);
    void runSearch({ nextConcepts: next });
  }

  function addConcept(event: React.FormEvent) {
    event.preventDefault();
    const value = newConcept.trim();
    if (!value) return;
    const next = [...concepts, value];
    setConcepts(next);
    setNewConcept('');
    void runSearch({ nextConcepts: next });
  }

  function findSimilar(hit: CorpusSearchHit) {
    setSimilarTo(hit);
    void runSearch({ nextSimilar: hit });
  }

  function clearSimilar() {
    setSimilarTo(null);
    void runSearch({ nextSimilar: null });
  }

  async function copyCitation() {
    if (!selected) return;
    const citation = [
      selected.speaker.name,
      selected.session.title || 'Parliamentary sitting',
      formatDate(selected.session.date),
      selected.source_url || selected.session.url || '',
    ].filter(Boolean).join(' · ');
    try {
      await navigator.clipboard.writeText(citation);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      setError('Could not copy the citation to the clipboard.');
    }
  }

  const counts = results?.counts ?? {};
  const resultCount = results?.results?.length ?? 0;
  const totalCount = results?.total ?? resultCount;
  const index = results?.index;
  const fullSpeechText = detail?.full_text
    || selected?.full_text
    || selected?.snippets.map(snippet => snippet.text).join('\n\n')
    || '';

  return (
    <section
      id="corpus-search-panel"
      className="bg-slate-900 rounded-2xl border border-slate-800 shadow-sm overflow-hidden"
    >
      <div className="bg-gradient-to-r from-slate-900 via-slate-900 to-cyan-900/35 px-5 py-4 border-b border-slate-800">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div className="flex items-start gap-3">
            <div className="mt-0.5 rounded-xl border border-cyan-500/30 bg-cyan-500/10 p-2 text-cyan-300">
              <Search className="h-5 w-5" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-base font-semibold text-white tracking-tight">
                  Parliamentary Corpus Search
                </h2>
                <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[10px] font-mono uppercase tracking-wide text-cyan-200">
                  Search workspace
                </span>
              </div>
              <p className="mt-0.5 text-xs text-slate-400">
                Search the parliamentary record by topic, speaker, date and
                concept. Results are grouped by speech; matched terms are
                marked in each excerpt.
              </p>
            </div>
          </div>
          <div className="flex items-center gap-3 text-[11px] font-mono text-slate-400">
            {index?.chunk_count ? (
              <span>
                {formatCount(index.chunk_count)} passages ·{' '}
                {formatCount(index.speech_count)} turns
                {index.party_coverage !== undefined
                  ? ` · ${index.party_coverage}% party coverage`
                  : ''}
              </span>
            ) : (
              <span>Lexical index ready</span>
            )}
            <button
              type="button"
              onClick={() => void runSearch()}
              disabled={loading || (!input.trim() && !concepts.length)}
              className="rounded-lg border border-slate-700 bg-slate-950 p-1.5 text-slate-400 transition-colors hover:text-white disabled:opacity-50"
              title="Run the current search again"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            </button>
          </div>
        </div>
      </div>

      <div className="space-y-4 p-4 sm:p-5">
        <form onSubmit={submitSearch} className="flex flex-col gap-2 sm:flex-row">
          <div className="relative flex-1">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-500" />
            <input
              id="corpus-search-input"
              type="search"
              value={input}
              onChange={event => setInput(event.target.value)}
              placeholder="Search any topic — e.g. violence, education, public debt"
              aria-label="Search parliamentary speeches"
              className="w-full rounded-xl border border-slate-700 bg-slate-950 py-2.5 pl-9 pr-10 text-xs text-white placeholder:text-slate-600 focus:border-cyan-500/70 focus:outline-none focus:ring-1 focus:ring-cyan-500/30"
            />
            {input && (
              <button
                type="button"
                onClick={() => setInput('')}
                className="absolute right-2 top-1/2 -translate-y-1/2 rounded p-1 text-slate-500 hover:text-slate-200"
                title="Clear search text"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
          <button
            type="submit"
            disabled={loading || !input.trim()}
            className="flex items-center justify-center gap-2 rounded-xl border border-cyan-500/50 bg-cyan-600 px-4 py-2.5 text-xs font-semibold text-white shadow-sm transition-colors hover:bg-cyan-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Search className="h-4 w-4" />
            )}
            <span>{loading ? 'Searching…' : 'Search corpus'}</span>
          </button>
        </form>

        <div className="flex flex-col gap-2 xl:flex-row xl:items-center xl:justify-between">
          <div className="flex flex-wrap items-center gap-2">
            {concepts.map(concept => (
              <span
                key={concept}
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium ${conceptTone(concept)}`}
              >
                <span>{concept}</span>
                <button
                  type="button"
                  onClick={() => removeConcept(concept)}
                  disabled={concepts.length <= 1}
                  className="rounded-full p-0.5 text-white/60 transition-colors hover:bg-white/10 hover:text-white disabled:cursor-not-allowed disabled:opacity-30"
                  title={concepts.length <= 1 ? 'Keep at least one concept' : `Remove ${concept}`}
                >
                  <X className="h-3 w-3" />
                </button>
              </span>
            ))}

            <form onSubmit={addConcept} className="flex items-center gap-1">
              <input
                value={newConcept}
                onChange={event => setNewConcept(event.target.value)}
                placeholder="Add concept"
                aria-label="Add another search concept"
                className="w-28 rounded-full border border-slate-800 bg-slate-950 px-2.5 py-1 text-[11px] text-slate-200 placeholder:text-slate-600 focus:border-cyan-500/60 focus:outline-none"
              />
              <button
                type="submit"
                disabled={!newConcept.trim()}
                className="rounded-full border border-slate-800 bg-slate-950 p-1 text-slate-400 transition-colors hover:text-cyan-200 disabled:opacity-40"
                title="Add concept"
              >
                <span aria-hidden="true" className="block px-0.5 text-xs leading-none">+</span>
              </button>
            </form>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {concepts.length > 1 && (
              <div className="flex rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-[11px] font-medium">
                <button
                  type="button"
                  onClick={() => chooseMode('all')}
                  className={`rounded-md px-2.5 py-1 transition-colors ${
                    mode === 'all'
                      ? 'bg-cyan-600 text-white shadow-sm'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                  title="Return speeches that match every concept"
                >
                  Both concepts
                </button>
                <button
                  type="button"
                  onClick={() => chooseMode('any')}
                  className={`rounded-md px-2.5 py-1 transition-colors ${
                    mode === 'any'
                      ? 'bg-cyan-600 text-white shadow-sm'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                  title="Return speeches that match either concept"
                >
                  Either concept
                </button>
              </div>
            )}
            <button
              type="button"
              onClick={() => setShowFilters(value => !value)}
              className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[11px] font-medium transition-colors ${
                showFilters
                  ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-200'
                  : 'border-slate-800 bg-slate-950 text-slate-400 hover:text-slate-200'
              }`}
            >
              <Filter className="h-3.5 w-3.5" />
              Filters
              {showFilters ? (
                <ChevronUp className="h-3 w-3" />
              ) : (
                <ChevronDown className="h-3 w-3" />
              )}
            </button>
          </div>
        </div>

        {showFilters && (
          <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-6">
              <label className="text-[11px] text-slate-400">
                From date
                <input
                  type="date"
                  value={filters.date_from ?? ''}
                  onChange={event => setFilters(current => ({
                    ...current,
                    date_from: event.target.value || undefined,
                  }))}
                  className="mt-1 w-full rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs text-white"
                />
              </label>
              <label className="text-[11px] text-slate-400">
                To date
                <input
                  type="date"
                  value={filters.date_to ?? ''}
                  onChange={event => setFilters(current => ({
                    ...current,
                    date_to: event.target.value || undefined,
                  }))}
                  className="mt-1 w-full rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs text-white"
                />
              </label>
              <label className="text-[11px] text-slate-400">
                Speaker id or name
                <input
                  value={filters.speaker_id ?? ''}
                  onChange={event => setFilters(current => ({
                    ...current,
                    speaker_id: event.target.value || undefined,
                  }))}
                  placeholder="e.g. grpar-… or Μητσοτάκης"
                  className="mt-1 w-full rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs text-white placeholder:text-slate-600"
                />
              </label>
              <label className="text-[11px] text-slate-400">
                Chamber
                <select
                  value={filters.chamber ?? ''}
                  onChange={event => setFilters(current => ({
                    ...current,
                    chamber: event.target.value || undefined,
                  }))}
                  className="mt-1 w-full rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs text-white"
                >
                  <option value="">Both chambers</option>
                  {chamberOptions.map(chamber => (
                    <option key={chamber.id} value={chamber.id}>
                      {chamber.label} ({chamber.count.toLocaleString()})
                    </option>
                  ))}
                </select>
              </label>
              <label className="text-[11px] text-slate-400">
                Party
                <select
                  value={filters.party ?? ''}
                  onChange={event => setFilters(current => ({
                    ...current,
                    party: event.target.value || undefined,
                  }))}
                  className="mt-1 w-full rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs text-white"
                >
                  <option value="">All parties</option>
                  {partyOptions.map(party => (
                    <option key={party.id} value={party.id}>
                      {party.label} ({party.count.toLocaleString()})
                    </option>
                  ))}
                </select>
              </label>
              <div className="flex flex-col justify-end gap-2">
                <label className="flex items-center gap-2 text-[11px] text-slate-300">
                  <input
                    type="checkbox"
                    checked={Boolean(filters.include_presiding)}
                    onChange={event => setFilters(current => ({
                      ...current,
                      include_presiding: event.target.checked,
                    }))}
                    className="accent-cyan-500"
                  />
                  Include presiding / procedural turns
                </label>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => void runSearch({ nextFilters: filters })}
                    className="rounded-lg bg-slate-800 px-2.5 py-1.5 text-[11px] font-medium text-white hover:bg-slate-700"
                  >
                    Apply filters
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      const next = { include_presiding: false };
                      setFilters(next);
                      void runSearch({ nextFilters: next });
                    }}
                    className="text-[11px] text-slate-500 hover:text-slate-300"
                  >
                    Reset
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}

        <div className="flex flex-wrap items-center gap-2 text-[11px]">
          {Object.entries(counts).map(([label, value]) => (
            <span
              key={label}
              className={`rounded-full border px-2.5 py-1 ${
                label === 'Both' || label === 'Total'
                  ? 'border-amber-500/30 bg-amber-500/10 text-amber-200'
                  : conceptTone(label)
              }`}
            >
              {label}: {formatCount(value)}
            </span>
          ))}
          <span className="text-slate-500">
            {resultCount < totalCount
              ? `${resultCount} of ${formatCount(totalCount)}`
              : formatCount(totalCount)}{' '}
            result{totalCount === 1 ? '' : 's'}
            {results?.elapsed_ms !== undefined
              ? ` · ${results.elapsed_ms} ms`
              : ''}
          </span>
          {!!results?.results?.length && onAnalyzeSpeeches && (
            <button
              type="button"
              onClick={() => onAnalyzeSpeeches(results.results ?? [])}
              className="ml-auto flex items-center gap-1.5 rounded-lg border border-violet-500/40 bg-violet-500/10 px-2.5 py-1 text-[10px] font-medium text-violet-200 transition-colors hover:bg-violet-500/20"
              title="Send this result set to the gini_chat_analyst workbench"
            >
              <Brain className="h-3 w-3" />
              Analyse {resultCount} result{resultCount === 1 ? '' : 's'}
            </button>
          )}
        </div>

        {error && (
          <div className="rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-[11px] text-red-200">
            {error}
          </div>
        )}

        {similarTo && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-cyan-500/30 bg-cyan-500/10 px-3 py-2 text-[11px] text-cyan-100">
            <span>
              Showing speeches similar to{' '}
              <strong className="text-white">{similarTo.speaker.name}</strong>
              {similarTo.session.date ? ` · ${formatDate(similarTo.session.date)}` : ''}
            </span>
            <button
              type="button"
              onClick={clearSimilar}
              className="rounded-md border border-cyan-500/40 px-2 py-1 font-medium text-cyan-100 hover:bg-cyan-500/20"
            >
              Clear similar search
            </button>
          </div>
        )}

        <div className="grid min-h-[420px] grid-cols-1 gap-4 xl:grid-cols-[minmax(0,0.95fr)_minmax(0,1.05fr)]">
          <div className="min-h-0 space-y-2 overflow-y-auto pr-1 xl:max-h-[620px]">
            {loading && (
              <div className="space-y-2">
                {[0, 1, 2].map(index => (
                  <div
                    key={index}
                    className="animate-pulse rounded-xl border border-slate-800 bg-slate-950/70 p-4"
                  >
                    <div className="h-3 w-1/3 rounded bg-slate-800" />
                    <div className="mt-3 h-2.5 w-full rounded bg-slate-800" />
                    <div className="mt-2 h-2.5 w-5/6 rounded bg-slate-800" />
                  </div>
                ))}
              </div>
            )}

            {!loading && !resultCount && !hasSearched && (
              <div className="flex min-h-[260px] flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-950/50 p-6 text-center">
                <Search className="h-8 w-8 text-slate-600" />
                <p className="mt-2 text-xs font-medium text-slate-300">
                  Search the parliamentary record
                </p>
                <p className="mt-1 max-w-sm text-[11px] text-slate-500">
                  Enter a topic, a phrase or a passage. Use a comma or “and”
                  between concepts when you want a combined result.
                </p>
              </div>
            )}

            {!loading && !resultCount && hasSearched && (
              <div className="flex min-h-[260px] flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-950/50 p-6 text-center">
                <Search className="h-8 w-8 text-slate-600" />
                <p className="mt-2 text-xs font-medium text-slate-300">
                  No matching speeches
                </p>
                <p className="mt-1 max-w-sm text-[11px] text-slate-500">
                  Try removing a concept, switching to “Either concept”, or
                  widening the date range.
                </p>
              </div>
            )}

            {!loading &&
              results?.results?.map((hit, index) => {
                const isActive = hit.speech_id === selected?.speech_id;
                return (
                  <button
                    key={hit.speech_id}
                    type="button"
                    onClick={() => setSelectedId(hit.speech_id)}
                    className={`w-full rounded-xl border p-3 text-left transition-all ${
                      isActive
                        ? 'border-cyan-500/60 bg-cyan-500/10 shadow-sm shadow-cyan-900/30'
                        : 'border-slate-800 bg-slate-950/70 hover:border-slate-700 hover:bg-slate-950'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="flex min-w-0 items-start gap-2">
                        <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-md bg-slate-800 font-mono text-[10px] text-slate-300">
                          {index + 1}
                        </span>
                        <div className="min-w-0">
                          <div className="truncate text-xs font-semibold text-white">
                            {hit.speaker.name}
                          </div>
                          <div className="mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[10px] text-slate-500">
                            {hit.speaker.role && <span>{hit.speaker.role}</span>}
                            <span className="inline-flex items-center gap-1">
                              <Calendar className="h-2.5 w-2.5" />
                              {formatDate(hit.session.date)}
                            </span>
                            {hit.chamber && (
                              <span className="max-w-[170px] truncate rounded border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 text-[9px] text-cyan-200">
                                {hit.chamber}
                              </span>
                            )}
                            {hit.speaker.party && (
                              <span
                                className="max-w-[150px] truncate rounded border border-slate-700 bg-slate-800/60 px-1.5 py-0.5 text-[9px] text-slate-300"
                                title={hit.speaker.party}
                              >
                                {hit.speaker.party}
                              </span>
                            )}
                          </div>
                        </div>
                      </div>
                      {hit.score !== undefined && (
                        <span className="shrink-0 rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                          {hit.score.toFixed(2)}
                        </span>
                      )}
                    </div>
                    <div className="mt-1 truncate text-[10px] text-slate-500">
                      {hit.session.title || 'Parliamentary sitting'}
                    </div>
                    <div className="mt-2 space-y-1.5">
                      {hit.snippets.slice(0, 2).map((snippet, snippetIndex) => (
                        <div
                          key={snippetIndex}
                          className="rounded-lg border border-slate-800/80 bg-slate-900/60 px-2.5 py-2 text-[11px] leading-relaxed text-slate-300"
                        >
                          {snippet.concept && (
                            <span className={`mr-1.5 inline-flex rounded border px-1.5 py-0.5 font-mono text-[9px] uppercase ${conceptTone(snippet.concept)}`}>
                              {snippet.concept}
                            </span>
                          )}
                          <HighlightedSnippet
                            text={snippet.text}
                            highlights={snippet.highlights}
                          />
                        </div>
                      ))}
                    </div>
                    <div className="mt-2 flex flex-wrap items-center gap-1.5">
                      {(hit.coverage ?? []).map(concept => (
                        <span
                          key={concept}
                          className={`rounded-full border px-1.5 py-0.5 text-[9px] font-medium ${conceptTone(concept)}`}
                        >
                          {concept}
                        </span>
                      ))}
                    </div>
                  </button>
                );
              })}
          </div>

          <div className="min-h-[360px] rounded-xl border border-slate-800 bg-slate-950/70">
            {selected ? (
              <div className="flex h-full min-h-[360px] flex-col">
                <div className="border-b border-slate-800 p-4">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <div className="flex items-center gap-2">
                        <User className="h-4 w-4 text-cyan-300" />
                        <h3 className="text-sm font-semibold text-white">
                          {selected.speaker.name}
                        </h3>
                      </div>
                      <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] text-slate-400">
                        {selected.speaker.role && <span>{selected.speaker.role}</span>}
                        <span className="inline-flex items-center gap-1">
                          <Calendar className="h-3 w-3" />
                          {formatDate(selected.session.date)}
                        </span>
                        {selected.session.year && (
                          <span className="rounded border border-slate-700 px-1.5 py-0.5 font-mono text-[10px]">
                            {selected.session.year}
                          </span>
                        )}
                        {selected.chamber && (
                          <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 text-[10px] text-cyan-200">
                            {selected.chamber}
                          </span>
                        )}
                        {selected.speaker.party && (
                          <span className="max-w-[180px] truncate rounded border border-slate-700 bg-slate-800/60 px-1.5 py-0.5 text-[10px] text-slate-300">
                            {selected.speaker.party}
                          </span>
                        )}
                      </div>
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {onAnalyzeSpeech && (
                        <button
                          type="button"
                          onClick={() => onAnalyzeSpeech(selected)}
                          className="flex items-center gap-1 rounded-lg border border-violet-500/40 bg-violet-500/10 px-2 py-1 text-[10px] font-medium text-violet-200 hover:bg-violet-500/20"
                          title="Open this speech in the NER and stylometry workbench"
                        >
                          <Brain className="h-3 w-3" />
                          Analyse
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => findSimilar(selected)}
                        className="flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-2 py-1 text-[10px] font-medium text-cyan-200 hover:bg-cyan-500/20"
                      >
                        <Layers className="h-3 w-3" />
                        Similar speeches
                      </button>
                      <button
                        type="button"
                        onClick={copyCitation}
                        className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-[10px] font-medium text-slate-300 hover:text-white"
                      >
                        {copied ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
                        {copied ? 'Copied' : 'Cite'}
                      </button>
                      {(selected.source_url || selected.session.url) && (
                        <a
                          href={selected.source_url || selected.session.url}
                          target="_blank"
                          rel="noreferrer"
                          className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-[10px] font-medium text-slate-300 hover:text-white"
                        >
                          <ExternalLink className="h-3 w-3" />
                          Source
                        </a>
                      )}
                    </div>
                  </div>
                  <div className="mt-2 text-xs font-medium text-slate-200">
                    {selected.session.title || 'Parliamentary sitting'}
                  </div>
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {(selected.coverage ?? []).map(concept => (
                      <span
                        key={concept}
                        className={`rounded-full border px-2 py-0.5 text-[10px] font-medium ${conceptTone(concept)}`}
                      >
                        matched: {concept}
                      </span>
                    ))}
                    {(detail?.char_count ?? selected.char_count) && (
                      <span className="rounded-full border border-slate-700 px-2 py-0.5 text-[10px] text-slate-400">
                        {formatCount(detail?.char_count ?? selected.char_count)} chars
                      </span>
                    )}
                    {selected.is_presiding && (
                      <span className="rounded-full border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 text-[10px] text-amber-200">
                        presiding
                      </span>
                    )}
                  </div>
                </div>

                <div className="flex-1 overflow-y-auto p-4">
                  <div className="mb-2 flex items-center gap-2 text-[10px] font-mono uppercase tracking-wide text-slate-500">
                    <FileText className="h-3 w-3" />
                    Speech text
                    {detailLoading && (
                      <Loader2 className="h-3 w-3 animate-spin text-cyan-300" />
                    )}
                  </div>
                  {detailError && (
                    <div className="mb-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 py-1.5 text-[10px] text-amber-200">
                      {detailError} Showing the matched passages instead.
                    </div>
                  )}
                  <div className="whitespace-pre-wrap rounded-lg border border-slate-800 bg-slate-900/60 p-3 text-[12px] leading-relaxed text-slate-300">
                    <HighlightedSnippet
                      text={fullSpeechText}
                      highlights={detail?.highlights}
                    />
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 p-3">
                  <span className="text-[10px] text-slate-500">
                    Public parliamentary record · verify source terms
                  </span>
                  <button
                    type="button"
                    onClick={() => onUseSpeech?.(
                      fullSpeechText,
                      `${selected.speaker.name} · ${selected.session.date || 'speech'}`,
                    )}
                    disabled={!onUseSpeech || !fullSpeechText}
                    className="flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-600 px-2.5 py-1.5 text-[10px] font-semibold text-white hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    Use in Studio
                    <ArrowRight className="h-3 w-3" />
                  </button>
                </div>
              </div>
            ) : (
              <div className="flex h-full min-h-[360px] flex-col items-center justify-center p-8 text-center">
                <FileText className="h-8 w-8 text-slate-600" />
                <p className="mt-2 text-xs font-medium text-slate-300">
                  Select a speech to read it here
                </p>
                <p className="mt-1 max-w-xs text-[11px] text-slate-500">
                  Results are grouped by speech, not by chunk. Open a result
                  to see its matching passages and full record.
                </p>
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
