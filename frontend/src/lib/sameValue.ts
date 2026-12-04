/** Structural equality for JSON-shaped settings values. */
export function sameValue(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

/** Short human form of a default for a tooltip. */
export function showValue(v: unknown): string {
  if (v === undefined || v === null || v === "") return "(empty)";
  if (Array.isArray(v)) return v.length ? v.join(", ") : "(none)";
  if (typeof v === "boolean") return v ? "on" : "off";
  const s = String(v);
  return s.length > 60 ? `${s.slice(0, 57)}…` : s;
}
