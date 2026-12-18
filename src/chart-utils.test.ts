import { expect, test } from "bun:test";
import { costParetoFrontier, readableLogTicks } from "./chart-utils";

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

test("session frontier maximizes capacity and minimizes cost, including ties", () => {
  const points = [
    { x: 10, y: 100 }, { x: 20, y: 100 }, { x: 20, y: 100 },
    { x: 30, y: 200 }, { x: 15, y: 150 }, { x: 30, y: 250 },
  ];
  expect(costParetoFrontier(points, "max")).toEqual([points[1], points[2], points[3]]);
});

test("parameter frontier minimizes footprint and cost without mutating input", () => {
  const points = [{ x: 30, y: 50 }, { x: 10, y: 100 }, { x: 20, y: 150 }, { x: 10, y: 200 }];
  expect(costParetoFrontier(points, "min")).toEqual([points[1], points[0]]);
  expect(points[0].x).toBe(30);
});

test("frontier handles empty, single, zero-cost, and invalid points", () => {
  const free = { x: 2, y: 0 };
  expect(costParetoFrontier([], "max")).toEqual([]);
  expect(costParetoFrontier([free], "min")).toEqual([free]);
  expect(costParetoFrontier([
    free, { x: 1, y: 1 }, { x: 0, y: 2 }, { x: NaN, y: 1 },
    { x: 3, y: Infinity }, { x: 4, y: -1 },
  ], "max")).toEqual([free]);
});
