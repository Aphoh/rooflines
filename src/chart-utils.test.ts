import { expect, test } from "bun:test";
import { costIntelligenceFrontier, readableLogTicks } from "./chart-utils";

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

test("intelligence frontier minimizes cost and maximizes score, including ties", () => {
  const points = [
    { x: 100, y: 30 }, { x: 100, y: 40 }, { x: 100, y: 40 },
    { x: 200, y: 50 }, { x: 150, y: 35 }, { x: 250, y: 50 },
  ];
  expect(costIntelligenceFrontier(points)).toEqual([points[1], points[2], points[3]]);
});

test("frontier preserves real cost-intelligence tradeoffs and input order", () => {
  const points = [{ x: 3000, y: 60 }, { x: 100, y: 30 }, { x: 500, y: 45 }, { x: 1000, y: 40 }];
  expect(costIntelligenceFrontier(points)).toEqual([points[1], points[2], points[0]]);
  expect(points[0].x).toBe(3000);
});

test("frontier handles empty, single, zero-cost, and invalid points", () => {
  const free = { x: 0, y: 2 };
  expect(costIntelligenceFrontier([])).toEqual([]);
  expect(costIntelligenceFrontier([{ x: 0, y: 0 }])).toEqual([{ x: 0, y: 0 }]);
  expect(costIntelligenceFrontier([
    free, { x: 1, y: 1 }, { x: -1, y: 2 }, { x: NaN, y: 1 },
    { x: 3, y: Infinity }, { x: 4, y: -1 },
  ])).toEqual([free]);
});
