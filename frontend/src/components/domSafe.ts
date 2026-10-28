/** Stable DOM id fragment for arbitrary ids (agents, nodes). */
export function domSafe(value: string): string {
  return value.replace(/[^a-zA-Z0-9_-]/g, '_');
}
