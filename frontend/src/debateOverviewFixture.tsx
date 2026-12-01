/** Proof surface for the debate overview against a presentation fixture.
 *
 * The fixture lives beside this file so a headless proof (or an SSR smoke
 * test) can import the same data without mounting React. */

import { createRoot } from 'react-dom/client';
import DebateOverview from './components/DebateOverview';
import { DETAIL, SNAPSHOT } from './debateOverviewFixtureData';
import './index.css';

function DebateOverviewFixture() {
  return (
    <div className="flex h-[900px] bg-slate-950 p-4 text-slate-200">
      <DebateOverview detail={DETAIL} snapshot={SNAPSHOT} />
    </div>
  );
}

createRoot(document.getElementById('proof-root')!).render(
  <DebateOverviewFixture />,
);
