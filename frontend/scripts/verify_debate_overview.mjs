#!/usr/bin/env node
/** Verify the debate overview's structure without a browser.
 *
 * Bundles the real component with esbuild, renders it against the committed
 * fixture through react-dom/server, and asserts the tree, edge labels, the
 * em-dash score rule and the three side panels. This complements the proof
 * page: the page is for eyes, this script is for a fast regression check.
 *
 * Usage: node frontend/scripts/verify_debate_overview.mjs
 */

import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { build } from 'esbuild';

const here = fileURLToPath(new URL('.', import.meta.url));
const root = resolve(here, '..');
const work = mkdtempSync(join(tmpdir(), 'talos-debate-overview-'));

const entry = `
import { renderToStaticMarkup } from 'react-dom/server';
import DebateOverview from './src/components/DebateOverview';
import ApopsisLiveView from './src/components/ApopsisLiveView';
import { buildDebateTree } from './src/components/debateTree';
import { DETAIL, SNAPSHOT } from './src/debateOverviewFixtureData';

const tree = buildDebateTree(SNAPSHOT);
const html = renderToStaticMarkup(
  <DebateOverview detail={DETAIL} snapshot={SNAPSHOT} />,
);
const liveHtml = renderToStaticMarkup(
  <ApopsisLiveView
    snapshot={SNAPSHOT}
    issue={SNAPSHOT.issue.label}
    roster={SNAPSHOT.roster.agents}
    source="local"
    status="scored"
  />,
);
const checks = [
  ['six nodes', (html.match(/data-debate-node=/g) ?? []).length === 6],
  ['three roots', tree.stats.roots === 3],
  ['depth two', tree.stats.maxDepth === 2],
  ['nested reply', html.includes('data-debate-node="position:fixture-small-world:004"')],
  ['attack edge', html.includes('data-debate-edge="objectsTo"')],
  ['edge label', html.includes('objects to')],
  ['missing quality is em dash', html.includes('Q —')],
  ['extra target note', html.includes('also supports')],
  ['issue bar', html.includes('data-debate-issue=')],
  ['overview root', html.includes('data-debate-overview="true"')],
  ['score chart', html.includes('data-apopsis-chart="true"')],
  ['aspect table', html.includes('id="apopsis-aspect-table"')],
  ['stance clusters', html.includes('id="apopsis-stance-clusters"')],
  ['live per-turn section', liveHtml.includes('id="apopsis-per-turn-scores"')],
  ['live per-turn chart', liveHtml.includes('data-apopsis-chart="true"')],
  ['live score bars', liveHtml.includes('data-apopsis-bar="acceptance"')],
];
const failed = checks.filter(([, ok]) => !ok).map(([name]) => name);
console.log(JSON.stringify({
  ok: failed.length === 0,
  checks: checks.map(([name, ok]) => ({ name, ok })),
  failed,
  bytes: html.length,
}, null, 2));
if (failed.length > 0) process.exitCode = 1;
`;

try {
  const bundle = join(work, 'check.cjs');
  await build({
    stdin: {
      contents: entry,
      resolveDir: root,
      sourcefile: 'check.tsx',
      loader: 'tsx',
    },
    bundle: true,
    platform: 'node',
    format: 'cjs',
    jsx: 'automatic',
    outfile: bundle,
    logLevel: 'silent',
  });
  const result = spawnSync(process.execPath, [bundle], {
    cwd: root,
    encoding: 'utf8',
  });
  process.stdout.write(result.stdout ?? '');
  process.stderr.write(result.stderr ?? '');
  if (result.status !== 0) process.exitCode = 1;
} finally {
  rmSync(work, { recursive: true, force: true });
}
