/** Prefer familiar log ticks, but retain a numeric scale for narrow filtered ranges. */
export function readableLogTicks<T extends { value: number }>(ticks: T[]): T[] {
  const preferred = ticks.filter((tick) => {
    const magnitude = 10 ** Math.floor(Math.log10(tick.value));
    return [1, 2, 5].some((step) => Math.abs(tick.value / magnitude - step) < 0.001);
  });
  if (preferred.length >= 2) return preferred;
  const indexes = new Set([0, Math.floor((ticks.length - 1) / 2), ticks.length - 1]);
  return ticks.filter((_, index) => indexes.has(index));
}

/** Minimize cost (y), and maximize sessions or minimize parameter footprint (x).
 * Equal coordinates remain on the frontier; dominance needs one strict improvement.
 */
export function costParetoFrontier<T extends { x: number; y: number }>(
  points: T[],
  xDirection: "min" | "max",
): T[] {
  const valid = points.filter((point) =>
    Number.isFinite(point.x) && point.x > 0 && Number.isFinite(point.y) && point.y >= 0,
  );
  const betterX = (a: number, b: number) => xDirection === "max" ? a > b : a < b;
  return valid.filter((point) => !valid.some((other) =>
    (other.x === point.x || betterX(other.x, point.x)) && other.y <= point.y &&
    (betterX(other.x, point.x) || other.y < point.y),
  )).sort((a, b) => a.x - b.x);
}
