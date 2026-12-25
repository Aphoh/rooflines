import { expandLayerPattern } from "../src/kv";
import type {
  ArtificialAnalysisBenchmark,
  BenchmarkVersion,
  ManualModel,
  ModelArchitecture,
  ModelsDataset,
} from "../src/types";
import { AA_MODELS_URL } from "./aa-api";

const MANUAL_MODELS_PATH = "data/models.manual.json";
const AA_CACHE_PATHS = { "5.1": "data/aa-cache.json", "5.0": "data/aa-cache-v5.0.json" } as const;
const OUTPUT_PATH = "dist/data/models.json";
const AA_ATTRIBUTION_URL = "https://artificialanalysis.ai/";

interface RawArtificialAnalysisModel {
  id?: unknown;
  name?: unknown;
  slug?: unknown;
  model_creator?: {
    id?: unknown;
    name?: unknown;
    slug?: unknown;
  };
  evaluations?: Record<string, unknown>;
  pricing?: Record<string, unknown>;
  artificial_analysis_intelligence_index_cost?: { total_cost?: unknown } | null;
  performance_v3?: {
    mean_output_tokens_per_second?: unknown;
    mean_time_to_first_token_seconds?: unknown;
    mean_time_to_first_answer_token_seconds?: unknown;
  } | null;
}

interface ArtificialAnalysisCache {
  intelligence_index_version?: number;
  fetched_at?: string;
  source?: string;
  prompt_options?: unknown;
  data?: RawArtificialAnalysisModel[];
}

async function readJson<T>(path: string): Promise<T> {
  return (await Bun.file(path).json()) as T;
}

async function readOptionalJson<T>(path: string): Promise<T | null> {
  const file = Bun.file(path);
  if (!(await file.exists())) return null;
  return (await file.json()) as T;
}

function num(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function text(value: unknown): string | undefined {
  return typeof value === "string" && value.length > 0 ? value : undefined;
}

function normalizeKey(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, "");
}

function normalizeArtificialAnalysisModel(
  raw: RawArtificialAnalysisModel,
): ArtificialAnalysisBenchmark | null {
  const id = text(raw.id);
  const name = text(raw.name);
  const slug = text(raw.slug);
  if (!id || !name || !slug) return null;

  const evaluations = raw.evaluations || {};
  const pricing = raw.pricing || {};
  const inputPrice = num(pricing.price_1m_input_tokens);
  const outputPrice = num(pricing.price_1m_output_tokens);

  return {
    id,
    name,
    slug,
    creator: {
      id: text(raw.model_creator?.id),
      name: text(raw.model_creator?.name),
      slug: text(raw.model_creator?.slug),
    },
    intelligenceIndex: num(evaluations.artificial_analysis_intelligence_index),
    codingIndex: num(evaluations.artificial_analysis_coding_index),
    mathIndex: num(evaluations.artificial_analysis_math_index),
    totalSuiteCostUsd: num(raw.artificial_analysis_intelligence_index_cost?.total_cost),
    priceBlendedUsdPer1MTokens:
      inputPrice === undefined || outputPrice === undefined ? undefined : inputPrice * 0.75 + outputPrice * 0.25,
    priceInputUsdPer1MTokens: inputPrice,
    priceOutputUsdPer1MTokens: outputPrice,
    meanOutputTokensPerSecond: num(raw.performance_v3?.mean_output_tokens_per_second),
    meanTimeToFirstTokenSeconds: num(raw.performance_v3?.mean_time_to_first_token_seconds),
    meanTimeToFirstAnswerTokenSeconds: num(raw.performance_v3?.mean_time_to_first_answer_token_seconds),
  };
}

function buildArtificialAnalysisIndex(models: ArtificialAnalysisBenchmark[]) {
  const byId = new Map<string, ArtificialAnalysisBenchmark>();
  const bySlug = new Map<string, ArtificialAnalysisBenchmark>();
  const byName = new Map<string, ArtificialAnalysisBenchmark>();

  for (const model of models) {
    byId.set(model.id, model);
    bySlug.set(model.slug, model);
    byName.set(normalizeKey(model.name), model);
    byName.set(normalizeKey(model.slug), model);
  }

  return { byId, bySlug, byName };
}

function matchArtificialAnalysisModel(
  manual: ManualModel,
  index: ReturnType<typeof buildArtificialAnalysisIndex>,
): ArtificialAnalysisBenchmark | null {
  if (manual.aa?.id) {
    const match = index.byId.get(manual.aa.id);
    if (match) return match;
  }

  if (manual.aa?.slug) {
    const match = index.bySlug.get(manual.aa.slug);
    if (match) return match;
  }

  const names = [manual.name, ...(manual.aa?.aliases || [])];
  for (const name of names) {
    const match = index.byName.get(normalizeKey(name));
    if (match) return match;
  }

  return null;
}

function normalizeArchitecture(architecture: ModelArchitecture): ModelArchitecture {
  const expanded = expandLayerPattern(architecture);
  const { layer_pattern: _layerPattern, ...withoutPattern } = expanded;
  return withoutPattern;
}

const manualModels = await readJson<ManualModel[]>(MANUAL_MODELS_PATH);
const versions = Object.keys(AA_CACHE_PATHS) as BenchmarkVersion[];
const snapshots = Object.fromEntries(await Promise.all(versions.map(async (version) => {
  const cache = await readOptionalJson<ArtificialAnalysisCache>(AA_CACHE_PATHS[version]);
  if (cache && cache.intelligence_index_version !== Number(version)) {
    throw new Error(`${AA_CACHE_PATHS[version]} must contain Intelligence Index v${version}; got ${cache.intelligence_index_version}`);
  }
  const aaModels = (cache?.data || [])
    .map(normalizeArtificialAnalysisModel)
    .filter((model): model is ArtificialAnalysisBenchmark => model !== null);
  return [version, { cache, aaModels, index: buildArtificialAnalysisIndex(aaModels), matchedModelCount: 0 }];
}))) as Record<BenchmarkVersion, {
  cache: ArtificialAnalysisCache | null;
  aaModels: ArtificialAnalysisBenchmark[];
  index: ReturnType<typeof buildArtificialAnalysisIndex>;
  matchedModelCount: number;
}>;

const models = manualModels.map((manual) => {
  const artificialAnalysisByVersion = Object.fromEntries(versions.map((version) => {
    const snapshot = snapshots[version];
    // Unversioned manual fallbacks must never backfill another benchmark suite.
    const match = matchArtificialAnalysisModel(manual, snapshot.index);
    if (match) snapshot.matchedModelCount += 1;
    return [version, match];
  })) as Record<BenchmarkVersion, ArtificialAnalysisBenchmark | null>;

  return {
    name: manual.name,
    architecture: normalizeArchitecture(manual.architecture),
    artificialAnalysisByVersion,
  };
});

const dataset: ModelsDataset = {
  generatedAt: snapshots["5.1"].cache?.fetched_at || null,
  defaults: {
    seqLen: 131072,
    gpuMemoryGB: 288,
    cpuMemoryGBPerGpu: 240,
    numGpus: 72,
    memoryUtilization: 0.9,
  },
  artificialAnalysisByVersion: Object.fromEntries(versions.map((version) => {
    const { cache, aaModels, matchedModelCount } = snapshots[version];
    return [version, {
      source: cache?.source || AA_MODELS_URL,
      attributionUrl: AA_ATTRIBUTION_URL,
      fetchedAt: cache?.fetched_at || null,
      modelCount: aaModels.length,
      matchedModelCount,
      promptOptions: cache?.prompt_options,
    }];
  })) as ModelsDataset["artificialAnalysisByVersion"],
  models,
};

await Bun.$`mkdir -p dist/data`;
await Bun.write(OUTPUT_PATH, `${JSON.stringify(dataset, null, 2)}\n`);

console.log(
  `Wrote ${models.length} models to ${OUTPUT_PATH} (${versions.map((version) => `v${version}: ${snapshots[version].matchedModelCount} matched`).join(", ")})`,
);
