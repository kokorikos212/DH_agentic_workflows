/** Backend location, session token and static-hosting behaviour for the SPA.
 *
 * When FastAPI serves the built SPA, every API path is same-origin
 * (`/api/...`) and `VITE_API_BASE_URL` stays empty. A static host such as
 * GitHub Pages has no backend behind it, so CI sets `VITE_API_BASE_URL` to
 * the reachable FastAPI origin (a tunnel or deployed host). When no backend
 * is configured on a static host, the client answers from deterministic
 * fixtures instead of issuing requests that are guaranteed to 404.
 *
 * Session auth uses `Authorization: Bearer <token>` persisted in
 * `sessionStorage` (per-tab, cleared on close). Every request goes through
 * `apiFetch` so the base URL, bearer header, 401 handling and request timeout
 * are applied in exactly one place.
 */
import { staticDemoResponse } from './staticDemo';

const rawBase = (import.meta.env.VITE_API_BASE_URL ?? '').trim();

/** Backend origin without a trailing slash; empty means same-origin. */
export const API_BASE_URL = rawBase.replace(/\/+$/, '');

const host = typeof window === 'undefined' ? '' : window.location.hostname;

/** True when this page is a static deployment with no backend configured.
 *  `VITE_DEMO_MODE=true` forces it (useful for previewing the static build
 *  locally); otherwise GitHub Pages hosting with no API base implies it. */
export const STATIC_DEMO =
  import.meta.env.VITE_DEMO_MODE === 'true'
  || (import.meta.env.PROD && !API_BASE_URL && /(^|\.)github\.io$/.test(host));

const SESSION_TOKEN_KEY = 'talos.session_token';
export const DEFAULT_REQUEST_TIMEOUT_MS = 120_000;
export const STREAM_IDLE_TIMEOUT_MS = 45_000;
/** Dispatched when the session ends (401 or explicit logout). */
export const SESSION_ENDED_EVENT = 'talos:unauthorized';

/** Prefix a same-origin API path with the configured backend origin. */
export function apiUrl(path: string): string {
  if (!API_BASE_URL || !path.startsWith('/')) return path;
  return `${API_BASE_URL}${path}`;
}

// ── Session token (sessionStorage) ──────────────────────────────────────────

export function getSessionToken(): string {
  try {
    return typeof sessionStorage === 'undefined'
      ? ''
      : (sessionStorage.getItem(SESSION_TOKEN_KEY) ?? '');
  } catch {
    return '';
  }
}

export function setSessionToken(token: string): void {
  try {
    if (typeof sessionStorage === 'undefined') return;
    if (token) sessionStorage.setItem(SESSION_TOKEN_KEY, token);
    else sessionStorage.removeItem(SESSION_TOKEN_KEY);
  } catch {
    /* storage may be unavailable in private mode; requests still work */
  }
}

export function clearSessionToken(): void {
  setSessionToken('');
}

/** True when protected workspace requests may carry a session credential.
 *  Static previews answer from fixtures; otherwise a token must exist. */
export function hasActiveSession(): boolean {
  return STATIC_DEMO || Boolean(getSessionToken());
}

/** Clear the session and notify workspace panels to abort in-flight work.
 *  Called on a 401 and available as the one hook for an explicit logout. */
export function endSession(): void {
  clearSessionToken();
  if (typeof window !== 'undefined') {
    window.dispatchEvent(new Event(SESSION_ENDED_EVENT));
  }
}

const PUBLIC_API_PATHS = new Set(['/api/auth', '/api/health']);

function isPublicApiPath(path: string): boolean {
  let pathname = path.split('?')[0];
  try {
    pathname = new URL(path, 'http://talos.local').pathname;
  } catch {
    /* keep the query-stripped fallback */
  }
  return PUBLIC_API_PATHS.has(pathname);
}

// ── Signals & timeouts ──────────────────────────────────────────────────────

/** Combine abort signals using AbortSignal.any when available. */
export function combineSignals(
  signals: Array<AbortSignal | undefined | null>,
): AbortSignal {
  const present = signals.filter((s): s is AbortSignal => Boolean(s));
  if (present.length === 0) return new AbortController().signal;
  if (present.length === 1) return present[0];
  const anyFn = (AbortSignal as unknown as { any?: (list: AbortSignal[]) => AbortSignal }).any;
  if (typeof anyFn === 'function') return anyFn.call(AbortSignal, present);
  const controller = new AbortController();
  for (const source of present) {
    if (source.aborted) {
      controller.abort(source.reason);
      break;
    }
    source.addEventListener('abort', () => controller.abort(source.reason), {
      once: true,
    });
  }
  return controller.signal;
}

/** Fetch an API path from the configured backend, or its static fixture.
 *
 * Every API call in `api.ts` goes through here so the base URL, bearer token
 * and timeout policy live in one place. A 401 on a protected endpoint clears
 * the stored session and asks the app to return to the login page.
 */
export type ApiFetchInit = RequestInit & { timeoutMs?: number };

export function apiFetch(
  path: string,
  init?: ApiFetchInit,
): Promise<Response> {
  if (STATIC_DEMO) return Promise.resolve(staticDemoResponse(path));
  const options = (init ?? {}) as ApiFetchInit;
  const { timeoutMs, signal: callerSignal, ...rest } = options;
  const headers = new Headers(rest.headers ?? undefined);
  const token = getSessionToken();
  if (token) headers.set('Authorization', `Bearer ${token}`);
  if (!token && !isPublicApiPath(path)) {
    // A protected workspace call after logout/expiry must not hit the
    // network (and log a spurious 401). Return the same shape an
    // unauthenticated backend would, without dispatching another event.
    return Promise.resolve(
      new Response(JSON.stringify({ detail: 'Authentication required.' }), {
        status: 401,
        headers: { 'Content-Type': 'application/json' },
      }),
    );
  }
  const timeoutController = new AbortController();
  // `timeoutMs: 0` (or negative) disables the overall timeout. Streaming
  // callers use this because their own idle watchdog resets on heartbeats.
  const timeout = timeoutMs !== undefined && timeoutMs <= 0
    ? null
    : setTimeout(
        () => timeoutController.abort(new Error('request timed out')),
        timeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS,
      );
  const signal = combineSignals(
    timeout === null
      ? [callerSignal]
      : [callerSignal, timeoutController.signal],
  );
  return fetch(apiUrl(path), { ...rest, headers, signal })
    .then(response => {
      if (timeout !== null) clearTimeout(timeout);
      if (response.status === 401 && !isPublicApiPath(path)) {
        endSession();
      }
      return response;
    })
    .catch(error => {
      if (timeout !== null) clearTimeout(timeout);
      throw error;
    });
}

// ── Streaming idle watchdog ─────────────────────────────────────────────────

export interface StreamWatchdog {
  /** Combined signal to pass to `apiFetch`. */
  signal: AbortSignal;
  /** Call after every received chunk to reset the idle timer. */
  touch: () => void;
  /** Release the timer when the stream ends or errors. */
  dispose: () => void;
}

/** Abort a streaming fetch if no bytes arrive for `idleMs` milliseconds. */
export function createStreamWatchdog(
  callerSignal?: AbortSignal,
  idleMs: number = STREAM_IDLE_TIMEOUT_MS,
): StreamWatchdog {
  const idleController = new AbortController();
  let timer: ReturnType<typeof setTimeout> | null = null;
  const arm = () => {
    if (timer !== null) clearTimeout(timer);
    timer = setTimeout(
      () => idleController.abort(new Error('stream idle timeout')),
      idleMs,
    );
  };
  arm();
  return {
    signal: combineSignals([callerSignal, idleController.signal]),
    touch: () => arm(),
    dispose: () => {
      if (timer !== null) clearTimeout(timer);
      timer = null;
    },
  };
}

// ── Authenticated downloads ────────────────────────────────────────────────

function filenameFromDisposition(header: string | null): string {
  if (!header) return '';
  const utf8 = /filename\*=UTF-8''([^;]+)/i.exec(header);
  if (utf8?.[1]) {
    try {
      return decodeURIComponent(utf8[1].trim().replace(/^"|"$/g, ''));
    } catch {
      /* fall through to the ascii form */
    }
  }
  const plain = /filename="?([^";]+)"?/i.exec(header);
  return plain?.[1]?.trim() ?? '';
}

/** Fetch an attachment with the session bearer token and save it as a Blob.
 *
 * Bare `<a href>` links cannot carry the Authorization header, so downloads
 * go through `apiFetch` -> `blob()` -> `URL.createObjectURL`. The filename is
 * read from `Content-Disposition` when the server supplies one.
 */
export async function downloadWithAuth(
  pathOrUrl: string,
  fallbackName = 'download',
): Promise<void> {
  const res = await apiFetch(pathOrUrl, { timeoutMs: 300_000 });
  if (!res.ok) {
    throw new Error(`Download failed (${res.status})`);
  }
  const blob = await res.blob();
  const disposition = res.headers.get('Content-Disposition');
  const filename = filenameFromDisposition(disposition) || fallbackName;
  const objectUrl = URL.createObjectURL(blob);
  try {
    const anchor = document.createElement('a');
    anchor.href = objectUrl;
    anchor.download = filename;
    anchor.rel = 'noopener';
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
  } finally {
    setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
  }
}
