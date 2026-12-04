/** Backend location and static-hosting behaviour for the SPA.
 *
 * When FastAPI serves the built SPA, every API path is same-origin
 * (`/api/...`) and `VITE_API_BASE_URL` stays empty. A static host such as
 * GitHub Pages has no backend behind it, so CI sets `VITE_API_BASE_URL` to
 * the reachable FastAPI origin (a tunnel or deployed host). When no backend
 * is configured on a static host, the client answers from deterministic
 * fixtures instead of issuing requests that are guaranteed to 404.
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

/** Prefix a same-origin API path with the configured backend origin. */
export function apiUrl(path: string): string {
  if (!API_BASE_URL || !path.startsWith('/')) return path;
  return `${API_BASE_URL}${path}`;
}

/** Fetch an API path from the configured backend, or its static fixture.
 *
 * Every API call in `api.ts` goes through here so the base URL is applied in
 * exactly one place and the static build never emits a doomed `/api/...`
 * request against the Pages host. */
export function apiFetch(path: string, init?: RequestInit): Promise<Response> {
  if (STATIC_DEMO) return Promise.resolve(staticDemoResponse(path));
  return fetch(apiUrl(path), init);
}
