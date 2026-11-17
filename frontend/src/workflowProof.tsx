/** Proof surface for the Workflow Studio's deliberation and spatial canvas.
 *
 * Mounts the real `WorkflowStudio` against a real backend and a real vault,
 * so the headless-Chrome harness drives the same components the app serves —
 * the deliberation monitor, the spatial canvas, and the inline chat cells.
 * The login shell is deliberately skipped; it is not part of what this proof
 * verifies.
 *
 * Two hooks exist only here, not in the app: `__talosUnmountStudio` lets the
 * harness unmount the studio while a run is live (the App does the same when
 * it switches screens), and `__talosSlowReads` delays `/api/files/read` so a
 * stale manifest result can be forced to race the next run. */
import { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { readDeliberationManifest } from './api';
import WorkflowStudio from './components/WorkflowStudio';
import './index.css';

declare global {
  interface Window {
    __talosReadManifest?: typeof readDeliberationManifest;
    __talosUnmountStudio?: () => void;
    __talosSlowReads?: boolean;
  }
}

// The harness reads the manifest through the same client the panel uses, so
// its pending/error assertions exercise the shipped code path.
window.__talosReadManifest = readDeliberationManifest;

const nativeFetch = window.fetch.bind(window);
window.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
  const url = typeof input === 'string'
    ? input
    : input instanceof URL
      ? input.href
      : input.url;
  if (window.__talosSlowReads && url.includes('/api/files/read')) {
    return new Promise<Response>((resolve, reject) => {
      window.setTimeout(() => {
        nativeFetch(input, init).then(resolve, reject);
      }, 1200);
    });
  }
  return nativeFetch(input, init);
};

function WorkflowProof() {
  const [mounted, setMounted] = useState(true);
  useEffect(() => {
    window.__talosUnmountStudio = () => setMounted(false);
    return () => {
      delete window.__talosUnmountStudio;
    };
  }, []);
  const params = new URLSearchParams(window.location.search);
  const user = params.get('user') ?? '';
  const project = params.get('project') ?? '';
  return (
    <div className="min-h-screen bg-slate-950 p-4 text-slate-200">
      {mounted ? (
        <WorkflowStudio user={user} project={project} onLog={() => {}} />
      ) : (
        <div id="proof-unmounted">unmounted</div>
      )}
    </div>
  );
}

createRoot(document.getElementById('proof-root')!).render(<WorkflowProof />);
