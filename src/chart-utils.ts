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
