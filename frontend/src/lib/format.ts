export function money(value: number | null | undefined, currency: string | null | undefined, whole = false): string {
  if (value == null || !Number.isFinite(value)) return "—";
  // No currency means the pricing data didn't say which one: show the amount without guessing a symbol.
  if (!currency) return whole ? Math.round(value).toString() : value.toFixed(2);
  try {
    return new Intl.NumberFormat("en-US", {
      style: "currency",
      currency,
      minimumFractionDigits: whole ? 0 : undefined,
      maximumFractionDigits: whole || value >= 1000 ? 0 : 2,
    }).format(value);
  } catch {
    return `${value.toFixed(2)} ${currency ?? ""}`.trim();
  }
}

export const pct = (p: number | null | undefined, digits = 0) =>
  p == null || !Number.isFinite(p) ? "—" : `${(p * 100).toFixed(digits)}%`;

export function longDate(iso: string | null | undefined): string | null {
  if (!iso) return null;
  const d = new Date(iso.length === 10 ? `${iso}T12:00:00` : iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
}

export const seconds = (s: number | undefined) => (s == null ? "" : s < 10 ? `${s.toFixed(1)}s` : `${Math.round(s)}s`);

export const titleCase = (s: string) => s.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
