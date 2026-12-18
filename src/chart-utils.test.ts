import { expect, test } from "bun:test";
import { readableLogTicks } from "./chart-utils";

test("keeps a numeric scale when filtered values fall between preferred log ticks", () => {
  const ticks = [16000, 17000, 18000, 19000].map((value) => ({ value }));
  expect(readableLogTicks(ticks).map((tick) => tick.value)).toEqual([16000, 17000, 19000]);
});

test("retains recognizable sparse ticks across broad log ranges", () => {
  const ticks = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000].map((value) => ({ value }));
  expect(readableLogTicks(ticks).map((tick) => tick.value)).toEqual([100, 200, 500, 1000]);
});

test("retains single ticks and tolerates an empty scale", () => {
  expect(readableLogTicks([{ value: 17 }])).toEqual([{ value: 17 }]);
  expect(readableLogTicks([])).toEqual([]);
});
