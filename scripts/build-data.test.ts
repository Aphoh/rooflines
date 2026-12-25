import { expect, test } from "bun:test";
import type { ModelsDataset } from "../src/types";

test("maps Free API benchmarks without borrowing performance from a different release", async () => {
  const cwd = (await Bun.$`mktemp -d`.text()).trim();
  try {
    await Bun.$`mkdir ${cwd}/data`;
    const architecture = { num_hidden_layers: 1, num_attention_heads: 1 };
    await Bun.write(`${cwd}/data/models.manual.json`, JSON.stringify([
      { name: "Ling-3.1-Flash-1019", aa: { slug: "ling-3-1-flash" }, architecture },
      { name: "Step-5-Preview", aa: { slug: "step-5-preview" }, architecture,
        artificialAnalysisFallback: { id: "fallback", name: "Step 5 Preview", slug: "step-5-preview", intelligenceIndex: 99, totalSuiteCostUsd: 1 } },
      { name: "Legacy", aa: { slug: "legacy" }, architecture },
    ]));
    await Bun.write(`${cwd}/data/aa-cache.json`, JSON.stringify({
      intelligence_index_version: 5.1,
      fetched_at: "2026-12-18T15:17:10.746Z",
      data: [
        {
          id: "ling-1001",
          name: "Ling 3.1 Flash",
          slug: "ling-3-1-flash-1001",
          performance_v3: { mean_output_tokens_per_second: 50, mean_time_to_first_token_seconds: 4.37, mean_time_to_first_answer_token_seconds: 12.3 },
        },
        {
          id: "ling-1019",
          name: "Ling 3.1 Flash 1019",
          slug: "ling-3-1-flash",
          evaluations: { artificial_analysis_intelligence_index: 30 },
          artificial_analysis_intelligence_index_cost: { total_cost: 2009.23, cost_per_task: { total_cost: 3.19 } },
          pricing: { price_1m_input_tokens: 0.3, price_1m_output_tokens: 0.9 },
          performance_v3: null,
        },
        {
          id: "step",
          name: "Step 5 Preview",
          slug: "step-5-preview",
          artificial_analysis_intelligence_index_cost: null,
          pricing: { price_1m_input_tokens: 1, price_1m_output_tokens: 2.7 },
          performance_v3: { mean_output_tokens_per_second: 110, mean_time_to_first_token_seconds: 5.39, mean_time_to_first_answer_token_seconds: "24.8" },
        },
      ],
    }));
    await Bun.write(`${cwd}/data/aa-cache-v5.0.json`, JSON.stringify({
      intelligence_index_version: 5,
      fetched_at: "2026-12-18T05:49:19.389Z",
      data: [{
        id: "ling-1019", name: "Ling 3.1 Flash 1019", slug: "ling-3-1-flash",
        evaluations: { artificial_analysis_intelligence_index: 80 },
        artificial_analysis_intelligence_index_cost: { total_cost: 100 },
        performance_v3: { mean_time_to_first_answer_token_seconds: 29.7 },
      }, {
        id: "legacy", name: "Legacy", slug: "legacy",
        evaluations: { artificial_analysis_intelligence_index: 90 },
        artificial_analysis_intelligence_index_cost: { total_cost: 50 },
      }],
    }));

    const scriptPath = decodeURIComponent(new URL("./build-data.ts", import.meta.url).pathname);
    const result = Bun.spawnSync([process.execPath, scriptPath], { cwd });
    expect(result.stderr.toString()).toBe("");
    expect(result.exitCode).toBe(0);
    const dataset: ModelsDataset = await Bun.file(`${cwd}/dist/data/models.json`).json();
    const [ling, step] = dataset.models.map((model) => model.artificialAnalysisByVersion["5.1"]);
    const [oldLing, oldStep] = dataset.models.map((model) => model.artificialAnalysisByVersion["5.0"]);
    expect(oldLing?.intelligenceIndex).toBe(80);
    expect(oldLing?.totalSuiteCostUsd).toBe(100);
    expect(oldLing?.meanTimeToFirstAnswerTokenSeconds).toBe(29.7);
    expect(oldStep).toBeNull();
    const legacy = dataset.models[2];
    expect(legacy.artificialAnalysisByVersion["5.1"]).toBeNull();
    expect(legacy.artificialAnalysisByVersion["5.0"]?.intelligenceIndex).toBe(90);
    expect(legacy.artificialAnalysisByVersion["5.0"]?.totalSuiteCostUsd).toBe(50);
    expect(step?.intelligenceIndex).toBeUndefined();
    expect(dataset.artificialAnalysisByVersion["5.1"].fetchedAt).toBe("2026-12-18T15:17:10.746Z");
    expect(dataset.artificialAnalysisByVersion["5.0"].fetchedAt).toBe("2026-12-18T05:49:19.389Z");
    expect(ling?.id).toBe("ling-1019");
    expect(ling?.intelligenceIndex).toBe(30);
    expect(ling?.totalSuiteCostUsd).toBe(2009.23);
    expect(step?.totalSuiteCostUsd).toBeUndefined();
    expect(ling?.priceBlendedUsdPer1MTokens).toBeCloseTo(0.45);
    expect(ling?.meanOutputTokensPerSecond).toBeUndefined();
    expect(ling?.meanTimeToFirstTokenSeconds).toBeUndefined();
    expect(ling?.meanTimeToFirstAnswerTokenSeconds).toBeUndefined();
    expect(step?.priceBlendedUsdPer1MTokens).toBeCloseTo(1.425);
    expect(step?.meanOutputTokensPerSecond).toBe(110);
    expect(step?.meanTimeToFirstTokenSeconds).toBe(5.39);
    expect(step?.meanTimeToFirstAnswerTokenSeconds).toBeUndefined();
  } finally {
    await Bun.$`rm -r ${cwd}`;
  }
});

test("rejects caches from a different suite instead of silently relabeling scores", async () => {
  const cwd = (await Bun.$`mktemp -d`.text()).trim();
  try {
    await Bun.$`mkdir ${cwd}/data`;
    await Bun.write(`${cwd}/data/models.manual.json`, "[]");
    const scriptPath = decodeURIComponent(new URL("./build-data.ts", import.meta.url).pathname);
    for (const [filename, version] of [["aa-cache.json", 5], ["aa-cache-v5.0.json", 5.1]] as const) {
      await Bun.write(`${cwd}/data/${filename}`, JSON.stringify({ intelligence_index_version: version, data: [] }));
      const result = Bun.spawnSync([process.execPath, scriptPath], { cwd });
      expect(result.exitCode).not.toBe(0);
      expect(result.stderr.toString()).toContain(`${filename} must contain Intelligence Index`);
      await Bun.$`rm ${cwd}/data/${filename}`;
    }
  } finally {
    await Bun.$`rm -r ${cwd}`;
  }
});
