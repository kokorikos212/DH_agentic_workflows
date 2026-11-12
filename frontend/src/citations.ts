/** Citation parsing shared by the chat and the experiment views.
 *
 * A citation is `[` + an id + `]`, where the id grammar is the one the
 * backend enforces on ingest: `[A-Za-z0-9][A-Za-z0-9._:-]{1,79}`. The UI
 * turns an id into a source link only when the same turn's traces carry a
 * record with that id; everything else stays literal text, which is how a
 * model-invented id is shown as suspicious rather than as a source. */
import type { MemoryChunkView, MemorySearchTrace } from './api';

export const CITATION_RE = /\[([A-Za-z0-9][A-Za-z0-9._:-]{1,79})\]/g;

export interface CitationSegment {
  text: string;
  /** Present when the segment is a syntactically valid citation. */
  id?: string;
}

/** Split `text` into literal segments and candidate citation tokens.
 *
 * The parse is syntactic only — whether an id names a real record is the
 * caller's decision, from the trace it already holds. */
export function parseCitations(text: string): CitationSegment[] {
  const segments: CitationSegment[] = [];
  let last = 0;
  CITATION_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = CITATION_RE.exec(text)) !== null) {
    if (match.index > last) {
      segments.push({ text: text.slice(last, match.index) });
    }
    segments.push({ text: match[0], id: match[1] });
    last = match.index + match[0].length;
    if (match[0].length === 0) {
      CITATION_RE.lastIndex += 1;
    }
  }
  if (last < text.length) {
    segments.push({ text: text.slice(last) });
  }
  return segments;
}

/** Every record a list of traces returned, keyed by chunk id.
 *
 * This is the map `CitedText` validates against: a citation is real only
 * when the same turn's traces carried the record. */
export function sourcesFromTraces(
  traces: MemorySearchTrace[],
): Map<string, MemoryChunkView> {
  const sources = new Map<string, MemoryChunkView>();
  for (const trace of traces) {
    for (const chunk of trace.chunks) {
      sources.set(chunk.chunk_id, chunk);
    }
  }
  return sources;
}

/** How many cited ids this text resolves against `sources`, and how many do
 *  not. `missing` is the anti-hallucination count the trace cell reports. */
export function citationReport(
  text: string,
  sources: Map<string, MemoryChunkView>,
): { found: number; missing: number } {
  let found = 0;
  let missing = 0;
  for (const segment of parseCitations(text)) {
    if (segment.id === undefined) continue;
    if (sources.has(segment.id)) found += 1;
    else missing += 1;
  }
  return { found, missing };
}
