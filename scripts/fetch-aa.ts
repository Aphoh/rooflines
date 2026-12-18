import { AA_MODELS_URL, fetchArtificialAnalysisModels } from "./aa-api";

const OUTPUT_PATH = "data/aa-cache.json";

const apiKey = Bun.env.ARTIFICIAL_ANALYSIS_API_KEY;
if (!apiKey) {
  console.error("Missing ARTIFICIAL_ANALYSIS_API_KEY. Copy .env.example to .env or export it.");
  process.exit(1);
}

const snapshot = await fetchArtificialAnalysisModels(apiKey);
await Bun.write(
  OUTPUT_PATH,
  `${JSON.stringify(
    { fetched_at: new Date().toISOString(), source: AA_MODELS_URL, ...snapshot },
    null,
    2,
  )}\n`,
);
console.log(`Wrote ${snapshot.data.length} Artificial Analysis LLM records to ${OUTPUT_PATH}`);
