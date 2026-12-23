import { useEffect, useMemo, useState } from 'react';
import type { FormEvent } from 'react';
import {
  AlertCircle,
  ChevronDown,
  FileText,
  Loader2,
  Search,
  Sparkles,
  Users,
} from 'lucide-react';
import {
  apiErrorMessage,
  searchChunks,
  type LeaderOption,
  type SpeechChunk,
} from '../api';

interface SpeakerSearchPanelProps {
  leaders: LeaderOption[];
  leadersLoading: boolean;
  leadersError: string | null;
  generating: boolean;
  generateBlocked: boolean;
  onGenerate: (chunks: SpeechChunk[]) => void;
}

export default function SpeakerSearchPanel({
  leaders,
  leadersLoading,
  leadersError,
  generating,
  generateBlocked,
  onGenerate,
}: SpeakerSearchPanelProps) {
  const [speakerId, setSpeakerId] = useState('');
  const [query, setQuery] = useState('');
  const [topic, setTopic] = useState('');
  const [keyword, setKeyword] = useState('');
  const [topK, setTopK] = useState(5);
  const [searching, setSearching] = useState(false);
  const [searched, setSearched] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [chunks, setChunks] = useState<SpeechChunk[]>([]);
  const [selected, setSelected] = useState<Set<string>>(new Set());

  useEffect(() => {
    if (!leaders.length) return;
    if (!speakerId || !leaders.some((leader) => leader.key === speakerId)) {
      setSpeakerId(leaders[0].key);
    }
  }, [leaders, speakerId]);

  const selectedChunks = useMemo(
    () => chunks.filter((chunk) => selected.has(chunk.chunk_id)),
    [chunks, selected],
  );

  const handleSearch = async (event: FormEvent) => {
    event.preventDefault();
    if (!speakerId || searching) return;
    setSearching(true);
    setSearchError(null);
    try {
      const fetched = await searchChunks({
        speaker_id: speakerId,
        query: query.trim(),
        topic: topic.trim(),
        keyword: keyword.trim(),
        top_k: topK,
      });
      setChunks(fetched);
      setSelected((previous) => {
        const next = new Set<string>();
        for (const id of previous) {
          if (fetched.some((chunk) => chunk.chunk_id === id)) next.add(id);
        }
        return next;
      });
      setSearched(true);
    } catch (error) {
      setSearchError(apiErrorMessage(error));
      setChunks([]);
      setSelected(new Set());
      setSearched(true);
    } finally {
      setSearching(false);
    }
  };

  const toggleChunk = (chunkId: string) => {
    setSelected((previous) => {
      const next = new Set(previous);
      if (next.has(chunkId)) next.delete(chunkId);
      else next.add(chunkId);
      return next;
    });
  };

  const generateDisabled =
    generating || generateBlocked || selectedChunks.length === 0;

  return (
    <section
      id="voter-alignment-search"
      className="rounded-xl border border-slate-800 bg-slate-900/70 shadow-lg shadow-slate-950/30"
    >
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-800 p-4">
        <div className="flex items-start gap-3">
          <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-cyan-800/60 bg-cyan-950/50 text-cyan-300">
            <Users className="h-4 w-4" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-white">
              Speaker Search &amp; Chunk Selector
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Search the Greek Parliament RAG corpus by politician
              (<span className="font-mono">leaders.yaml</span>), then select
              speech chunk(s) for the 6-role Plurals pipeline.
            </p>
          </div>
        </div>
        <span className="rounded-full border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono text-[10px] uppercase tracking-wider text-slate-400">
          RAG · speaker scoped
        </span>
      </div>

      <form onSubmit={handleSearch} className="space-y-3 p-4">
        {leadersError && (
          <div className="flex items-start gap-2 rounded-lg border border-rose-800/60 bg-rose-950/30 px-3 py-2 text-xs text-rose-200">
            <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span>Could not load leaders: {leadersError}</span>
          </div>
        )}

        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
          <label className="block">
            <span className="mb-1 block text-[11px] font-medium uppercase tracking-wider text-slate-400">
              Politician
            </span>
            <select
              id="voter-alignment-speaker"
              value={speakerId}
              onChange={(event) => setSpeakerId(event.target.value)}
              disabled={leadersLoading || !leaders.length}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-xs text-slate-100 disabled:opacity-50"
            >
              {leadersLoading && <option value="">Loading speakers…</option>}
              {!leadersLoading && !leaders.length && (
                <option value="">No speakers available</option>
              )}
              {leaders.map((leader) => (
                <option key={leader.key} value={leader.key}>
                  {leader.display_name}
                  {leader.party ? ` — ${leader.party}` : ''}
                </option>
              ))}
            </select>
          </label>

          <label className="block">
            <span className="mb-1 block text-[11px] font-medium uppercase tracking-wider text-slate-400">
              Semantic query
            </span>
            <input
              id="voter-alignment-query"
              type="text"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="π.χ. ιδιωτικά πανεπιστήμια"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-xs text-slate-100 placeholder:text-slate-600"
            />
          </label>

          <label className="block">
            <span className="mb-1 block text-[11px] font-medium uppercase tracking-wider text-slate-400">
              Topic filter
            </span>
            <input
              id="voter-alignment-topic"
              type="text"
              value={topic}
              onChange={(event) => setTopic(event.target.value)}
              placeholder="Optional metadata topic"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-xs text-slate-100 placeholder:text-slate-600"
            />
          </label>

          <label className="block">
            <span className="mb-1 block text-[11px] font-medium uppercase tracking-wider text-slate-400">
              Keyword filter
            </span>
            <input
              id="voter-alignment-keyword"
              type="text"
              value={keyword}
              onChange={(event) => setKeyword(event.target.value)}
              placeholder="Optional exact keyword"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-xs text-slate-100 placeholder:text-slate-600"
            />
          </label>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="text-[11px] text-slate-500">
            Leave query/keyword empty to list stored chunks (filtered by topic
            when given). Keyword filters are accent- and case-insensitive.
          </p>
          <div className="flex flex-wrap items-center gap-2">
            <label className="flex items-center gap-1.5 text-[11px] text-slate-400">
              <span>Top K</span>
              <select
                value={topK}
                onChange={(event) => setTopK(Number(event.target.value))}
                className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-200"
              >
                {[5, 10, 20, 30].map((value) => (
                  <option key={value} value={value}>
                    {value}
                  </option>
                ))}
              </select>
            </label>
            <button
              id="voter-alignment-search-button"
              type="submit"
              disabled={!speakerId || searching || leadersLoading}
              className="inline-flex items-center gap-2 rounded-lg bg-cyan-600 px-3.5 py-2 text-xs font-semibold text-white transition-colors hover:bg-cyan-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {searching ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Search className="h-3.5 w-3.5" />
              )}
              {searching ? 'Searching…' : 'Search chunks'}
            </button>
          </div>
        </div>
      </form>

      <div className="border-t border-slate-800 p-4">
        {searchError && (
          <div className="mb-3 flex items-start gap-2 rounded-lg border border-rose-800/60 bg-rose-950/30 px-3 py-2 text-xs text-rose-200">
            <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span>{searchError}</span>
          </div>
        )}

        {!searched && !searching && (
          <p className="rounded-lg border border-dashed border-slate-800 px-3 py-4 text-center text-xs text-slate-500">
            Run a search to retrieve speech chunks for the selected politician.
          </p>
        )}

        {searched && !searching && !searchError && !chunks.length && (
          <p className="rounded-lg border border-dashed border-slate-800 px-3 py-4 text-center text-xs text-slate-500">
            No speech chunks matched. Try clearing the keyword/topic or using a
            broader semantic query.
          </p>
        )}

        {chunks.length > 0 && (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[11px] font-mono uppercase tracking-wider text-slate-400">
                {chunks.length} chunk{chunks.length === 1 ? '' : 's'} returned ·{' '}
                {selectedChunks.length} selected
              </span>
              {selectedChunks.length > 0 && (
                <button
                  type="button"
                  onClick={() => setSelected(new Set())}
                  className="text-[11px] text-slate-400 underline decoration-dashed underline-offset-2 hover:text-slate-200"
                >
                  Clear selection
                </button>
              )}
            </div>

            <ul className="space-y-2">
              {chunks.map((chunk) => {
                const isSelected = selected.has(chunk.chunk_id);
                return (
                  <li
                    key={chunk.chunk_id}
                    className={`rounded-lg border transition-colors ${
                      isSelected
                        ? 'border-cyan-600/70 bg-cyan-950/20'
                        : 'border-slate-800 bg-slate-950/50 hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-start gap-3 p-3">
                      <input
                        id={`voter-chunk-${chunk.chunk_id}`}
                        type="checkbox"
                        checked={isSelected}
                        onChange={() => toggleChunk(chunk.chunk_id)}
                        className="mt-1 h-4 w-4 shrink-0 accent-cyan-500"
                      />
                      <div className="min-w-0 flex-1">
                        <label
                          htmlFor={`voter-chunk-${chunk.chunk_id}`}
                          className="flex cursor-pointer flex-wrap items-center gap-2"
                        >
                          <FileText className="h-3.5 w-3.5 shrink-0 text-slate-500" />
                          <span className="truncate text-xs font-semibold text-slate-100">
                            {chunk.speaker_name || chunk.speaker_id}
                          </span>
                          {chunk.date && (
                            <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                              {chunk.date}
                            </span>
                          )}
                          {chunk.topic && (
                            <span className="rounded border border-cyan-900/60 bg-cyan-950/30 px-1.5 py-0.5 text-[10px] text-cyan-200">
                              {chunk.topic}
                            </span>
                          )}
                          <span className="ml-auto shrink-0 rounded border border-amber-900/50 bg-amber-950/30 px-1.5 py-0.5 font-mono text-[10px] text-amber-200">
                            score {Number.isFinite(chunk.score) ? chunk.score.toFixed(3) : '—'}
                          </span>
                        </label>
                        <div className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[10px] text-slate-500">
                          <span>chunk: {chunk.chunk_id}</span>
                          <span>speaker: {chunk.speaker_id}</span>
                          {chunk.session_id && <span>session: {chunk.session_id}</span>}
                        </div>
                        <p className="mt-2 text-xs leading-relaxed text-slate-300 whitespace-pre-wrap">
                          {chunk.text.length > 220
                            ? `${chunk.text.slice(0, 220).trimEnd()}…`
                            : chunk.text}
                        </p>
                        {chunk.text.length > 0 && (
                          <details className="mt-2 rounded-md border border-slate-800 bg-slate-900/50">
                            <summary className="flex cursor-pointer items-center gap-1.5 px-2.5 py-1.5 text-[11px] text-slate-400 hover:text-slate-200">
                              <ChevronDown className="h-3 w-3" />
                              Show full Greek text
                            </summary>
                            <div className="border-t border-slate-800 px-3 py-2.5 text-xs leading-relaxed text-slate-200 whitespace-pre-wrap">
                              {chunk.text}
                            </div>
                          </details>
                        )}
                      </div>
                    </div>
                  </li>
                );
              })}
            </ul>

            <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-800 bg-slate-950/60 px-3 py-2.5">
              <p className="text-[11px] text-slate-400">
                {generateBlocked
                  ? 'A questionnaire job is active — wait for it to finish before generating another.'
                  : 'The selected chunks feed the 6-role Plurals Reverse-Question Framing pipeline.'}
              </p>
              <button
                id="voter-alignment-generate-button"
                type="button"
                onClick={() => onGenerate(selectedChunks)}
                disabled={generateDisabled}
                className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white transition-colors hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {generating ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Sparkles className="h-3.5 w-3.5" />
                )}
                {generating
                  ? 'Submitting…'
                  : `Generate Questionnaire (${selectedChunks.length})`}
              </button>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
