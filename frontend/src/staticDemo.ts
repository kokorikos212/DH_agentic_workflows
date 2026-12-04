/** Deterministic responses for the static (GitHub Pages) deployment.
 *
 * The public build has no FastAPI server behind it. Rather than let every
 * screen fire a request that is guaranteed to 404 and surface a raw network
 * error, the client answers from this table: login accepts any credentials,
 * listings come back empty, and actions report that the backend is not
 * connected. NDJSON endpoints receive one terminal envelope so their stream
 * readers settle instead of hanging.
 */

const DEMO_ERROR =
  'Static preview: the Talos backend is not connected. Start the FastAPI ' +
  'server, or set VITE_API_BASE_URL at build time, for live data.';

function json(body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { 'Content-Type': 'application/json' },
  });
}

function ndjson(frames: unknown[]): Response {
  const body = frames.map(frame => JSON.stringify(frame)).join('\n') + '\n';
  return new Response(body, {
    status: 200,
    headers: { 'Content-Type': 'application/x-ndjson' },
  });
}

/** Answer one API path for the static demo. The query string is ignored. */
export function staticDemoResponse(rawPath: string): Response {
  const path = rawPath.split('?')[0];

  // ── Sessions and listings the app loads on entry ────────────────────────
  if (path === '/api/auth') {
    return json({ ok: true, message: 'Static preview session (no backend).' });
  }
  if (path === '/api/projects') return json({ ok: true, projects: [] });
  if (path === '/api/files') return json({ ok: true, columns: [], rows: [] });
  if (path === '/api/user/files') {
    return json({ ok: true, entries: [], parent: null, rel_path: '' });
  }
  if (path === '/api/keys') return json({ ok: true, keys: {}, provider: 'deepseek' });
  if (path === '/api/agent/tools') return json({ ok: true, tools: [] });
  if (path === '/api/sparql/assistant/examples') {
    return json({ ok: true, examples: [] });
  }
  if (path === '/api/search/facets') return json({ ok: true, facets: {} });
  if (path === '/api/discourse/workflow-graph') {
    return json({ ok: true, nodes: [], edges: [] });
  }
  if (path === '/api/discourse/obsidian-canvas') {
    return json({ ok: true, canvases: [], nodes: [], edges: [] });
  }
  if (path === '/api/discourse/deliberation/runs'
      || path === '/api/discourse/deliberation/debate-runs') {
    return json({ ok: true, runs: [] });
  }
  if (path === '/api/discourse/deliberation/personal-log') {
    return json({ ok: true, pending: true, entries: [], rdf: '' });
  }
  if (path === '/api/discourse/experiments/logs') {
    return json({ ok: true, logs: [] });
  }
  if (path === '/api/discourse/experiments/reports') {
    return json({ ok: true, reports: [] });
  }

  // ── NDJSON streams: one terminal envelope, so readers settle ────────────
  if (path === '/api/agent/stream') {
    return ndjson([{
      type: 'final', ok: false, status: 'failed',
      error: DEMO_ERROR, total_duration_ms: 0,
    }]);
  }
  if (path === '/api/discourse/canvas-agent-chat') {
    return ndjson([{ type: 'final', ok: false, error: DEMO_ERROR }]);
  }
  if (path === '/api/discourse/deliberation/run'
      || path === '/api/discourse/experiments/network/run'
      || path === '/api/discourse/experiments/run') {
    return ndjson([{
      type: 'final', ok: false, status: 'failed',
      error: DEMO_ERROR, turns_completed: 0,
    }]);
  }

  // ── Everything else: a well-formed refusal, not a network error ─────────
  return json({ ok: false, error: DEMO_ERROR });
}
