import type {
  CapacityResult,
  CapacityScenario,
  KvCacheResult,
  KvDtype,
  LayerType,
  ModelArchitecture,
  WeightDtype,
} from "./types";

export const BYTES_PER_DTYPE: Record<KvDtype, number> = { bf16: 2, fp8: 1, fp4: 0.5 };
export const WEIGHT_BYTES: Record<WeightDtype, number> = { fp16: 2, bf16: 2, fp8: 1, mxfp8: 33 / 32, nvfp4: 0.56, mxfp4: 0.53 };

const MLA_ARCHITECTURES = new Set([
  "DeepseekV4ForCausalLM",
  "DeepseekV2ForCausalLM",
  "DeepseekV32ForCausalLM",
  "DeepseekV3ForCausalLM",
  "DeepseekV3ForCausalLMNextN",
  "DeepseekVL2ForCausalLM",
  "LongcatFlashForCausalLM",
  "MistralLarge3ForCausalLM",
  "PixtralForConditionalGeneration",
  "MiniCPM3ForCausalLM",
  "KimiK25ForConditionalGeneration",
  "KimiVLForConditionalGeneration",
  "KimiLinearForCausalLM",
  "GlmMoeDsaForCausalLM",
]);

const DEEPSEEK_V4_ARCHITECTURE = "DeepseekV4ForCausalLM";
const DEEPSEEK_V4_DEFAULT_CACHE_BLOCK_SIZE = 256;
const DEEPSEEK_V4_DEFAULT_CACHE_TOKEN_BYTES = 584;
const DEEPSEEK_V4_DEFAULT_CACHE_ALIGNMENT = 576;
const DEEPSEEK_V4_DEFAULT_SWA_BLOCK_SIZE = 64;
const DEEPSEEK_V4_C4_COMPRESSOR_BLOCK_SIZE = 4;
const DEEPSEEK_V4_C128_COMPRESSOR_BLOCK_SIZE = 8;
const FP32_BYTES = 4;

function dereferenceTextConfig(config: ModelArchitecture): ModelArchitecture {
  if (!config.text_config) return { ...config };

  const { text_config: textConfig, ...parentConfig } = config;
  return {
    ...parentConfig,
    ...textConfig,
    architectures: textConfig.architectures ?? config.architectures,
    total_params_b: textConfig.total_params_b ?? config.total_params_b,
    active_params_b: textConfig.active_params_b ?? config.active_params_b,
  };
}

function mapHybridOverrideType(type: string): LayerType {
  if (type === "*") return "full_attention";
  if (type === "M") return "linear_attention";
  return "mlp";
}

export function expandLayerPattern(rawConfig: ModelArchitecture): ModelArchitecture {
  const config = dereferenceTextConfig(rawConfig);
  if (config.layer_types) return { ...config };

  if (config.hybrid_layer_pattern) {
    return {
      ...config,
      layer_types: config.hybrid_layer_pattern.map((type) =>
        type === 1 ? "sliding_attention" : "full_attention",
      ),
    };
  }

  if (config.hybrid_override_pattern) {
    return {
      ...config,
      layer_types: [...config.hybrid_override_pattern].map(mapHybridOverrideType),
    };
  }

  if (!config.layer_pattern) return { ...config };

  const layerTypes: LayerType[] = [];
  for (let i = 0; i < config.layer_pattern.repeat; i += 1) {
    layerTypes.push(...config.layer_pattern.sequence);
  }
  layerTypes.push(...(config.layer_pattern.suffix || []));

  return {
    ...config,
    layer_types: layerTypes,
  };
}

export function isMLA(config: ModelArchitecture): boolean {
  if (config.kv_lora_rank) return true;
  return (config.architectures || []).some((architecture) => MLA_ARCHITECTURES.has(architecture));
}

function isDeepSeekV4(config: ModelArchitecture): boolean {
  return (
    config.model_type === "deepseek_v4" ||
    (config.architectures || []).includes(DEEPSEEK_V4_ARCHITECTURE)
  );
}

function isGemma4(config: ModelArchitecture): boolean {
  return (
    config.model_type === "gemma4" ||
    config.model_type === "gemma4_text" ||
    (config.architectures || []).some((architecture) => architecture.startsWith("Gemma4"))
  );
}

function isNemotronH(config: ModelArchitecture): boolean {
  return (
    config.model_type === "nemotron_h" ||
    (config.architectures || []).includes("NemotronHForCausalLM")
  );
}

function isMiniMaxM3(config: ModelArchitecture): boolean {
  return (
    config.model_type === "minimax_m3_vl" ||
    (config.architectures || []).some((architecture) =>
      architecture.startsWith("MiniMaxM3Sparse"),
    )
  );
}

function roundUp(value: number, alignment: number): number {
  return Math.ceil(value / alignment) * alignment;
}

export function getSlidingWindow(config: ModelArchitecture): number | null {
  let slidingWindow: number | Array<number | null> | null | undefined = config.sliding_window;
  if (Array.isArray(slidingWindow)) {
    slidingWindow = slidingWindow.find((value): value is number => value !== null) ?? null;
  }
  slidingWindow ??= config.sliding_window_size;
  if (config.use_sliding_window === false) return null;
  return typeof slidingWindow === "number" ? slidingWindow : null;
}

function calculateDeepSeekV4KVCache(config: ModelArchitecture): KvCacheResult {
  const numLayers = config.num_hidden_layers || 0;
  const headDim = config.head_dim || 512;
  const indexHeadDim = config.index_head_dim || 128;
  const slidingWindow = getSlidingWindow(config) || 128;
  const cacheBlockSize = config.deepseek_v4?.cache_block_size || DEEPSEEK_V4_DEFAULT_CACHE_BLOCK_SIZE;
  const cacheTokenBytes =
    config.deepseek_v4?.cache_token_bytes || DEEPSEEK_V4_DEFAULT_CACHE_TOKEN_BYTES;
  const cacheAlignment =
    config.deepseek_v4?.cache_alignment || DEEPSEEK_V4_DEFAULT_CACHE_ALIGNMENT;
  const includeIndexerCache = config.deepseek_v4?.include_indexer_cache ?? true;
  const includeFixedRawCaches = config.deepseek_v4?.include_fixed_raw_caches ?? true;

  const ratios = Array.from({ length: numLayers }, (_, index) =>
    Math.max(1, config.compress_ratios?.[index] ?? 1),
  );
  const c4Layers = ratios.filter((ratio) => ratio === 4).length;
  const c128Layers = ratios.filter((ratio) => ratio === 128).length;
  const swaOnlyLayers = ratios.filter((ratio) => ratio <= 1).length;

  const pageBytes = (bytes: number) => roundUp(bytes, cacheAlignment);
  const mainCacheBytesPerToken = ratios.reduce((total, ratio) => {
    if (ratio <= 1) return total;
    return total + pageBytes((cacheBlockSize / ratio) * cacheTokenBytes) / cacheBlockSize;
  }, 0);

  const indexerTokenBytes = indexHeadDim + Math.floor(indexHeadDim / 128) * FP32_BYTES;
  const indexerCacheBytesPerToken =
    includeIndexerCache && c4Layers > 0
      ? c4Layers * pageBytes((cacheBlockSize / 4) * indexerTokenBytes) / cacheBlockSize
      : 0;

  let fixedSwaBytesPerRequest = 0;
  let fixedCompressorBytesPerRequest = 0;
  if (includeFixedRawCaches) {
    const swaPageBytes = pageBytes(DEEPSEEK_V4_DEFAULT_SWA_BLOCK_SIZE * cacheTokenBytes);
    fixedSwaBytesPerRequest =
      numLayers * Math.ceil(slidingWindow / DEEPSEEK_V4_DEFAULT_SWA_BLOCK_SIZE) * swaPageBytes;

    const c4MainStateDim = 2 * 2 * headDim;
    const c4MainStatePageBytes = pageBytes(
      DEEPSEEK_V4_C4_COMPRESSOR_BLOCK_SIZE * c4MainStateDim * FP32_BYTES,
    );
    const c4MainFixedBytes =
      c4Layers *
      Math.ceil((2 * 4) / DEEPSEEK_V4_C4_COMPRESSOR_BLOCK_SIZE) *
      c4MainStatePageBytes;

    const c4IndexerStateDim = 2 * 2 * indexHeadDim;
    const c4IndexerStatePageBytes = pageBytes(
      DEEPSEEK_V4_C4_COMPRESSOR_BLOCK_SIZE * c4IndexerStateDim * FP32_BYTES,
    );
    const c4IndexerFixedBytes =
      includeIndexerCache && c4Layers > 0
        ? c4Layers *
          Math.ceil((2 * 4) / DEEPSEEK_V4_C4_COMPRESSOR_BLOCK_SIZE) *
          c4IndexerStatePageBytes
        : 0;

    const c128MainStateDim = 2 * headDim;
    const c128MainStatePageBytes = pageBytes(
      DEEPSEEK_V4_C128_COMPRESSOR_BLOCK_SIZE * c128MainStateDim * FP32_BYTES,
    );
    const c128MainFixedBytes =
      c128Layers *
      Math.ceil(128 / DEEPSEEK_V4_C128_COMPRESSOR_BLOCK_SIZE) *
      c128MainStatePageBytes;

    fixedCompressorBytesPerRequest =
      c4MainFixedBytes + c4IndexerFixedBytes + c128MainFixedBytes;
  }

  const fp8 = mainCacheBytesPerToken + indexerCacheBytesPerToken;

  return {
    // vLLM DeepSeek V4 forces fp8_ds_mla KV storage.
    bf16: fp8,
    fp8,
    fp4: fp8,
    nativeKvDtype: "fp8",
    useMLA: true,
    slidingWindow: null,
    numLayers,
    kvHeads: 1,
    headDim: cacheTokenBytes,
    vHeadDim: cacheTokenBytes,
    numFullLayers: c4Layers + c128Layers,
    numSlidingLayers: swaOnlyLayers,
    numLinearLayers: 0,
    numNoAttentionLayers: 0,
    hasHybrid: true,
    hasHybridLinear: false,
    maxCtx: config.max_position_embeddings || 1048576,
    fixedPerRequest: fixedSwaBytesPerRequest + fixedCompressorBytesPerRequest,
    deepseekV4: {
      c4Layers,
      c128Layers,
      swaOnlyLayers,
      mainCacheBytesPerToken,
      indexerCacheBytesPerToken,
      fixedSwaBytesPerRequest,
      fixedCompressorBytesPerRequest,
    },
  };
}

function calculateGemma4KVCache(config: ModelArchitecture): KvCacheResult {
  const numLayers = config.num_hidden_layers || config.layer_types?.length || 60;
  const layerTypes = config.layer_types || [];
  const numFullLayers =
    layerTypes.length > 0 ? layerTypes.filter((type) => type === "full_attention").length : numLayers;
  const numSlidingLayers = layerTypes.filter((type) => type === "sliding_attention").length;
  const numLinearLayers = layerTypes.filter((type) => type === "linear_attention").length;
  const numNoAttentionLayers = layerTypes.filter((type) => type === "mlp").length;

  const slidingKVHeads = config.num_key_value_heads || config.num_attention_heads || 16;
  const slidingHeadDim = config.head_dim || 256;
  const slidingVHeadDim = config.v_head_dim || slidingHeadDim;

  const fullKVHeads =
    config.attention_k_eq_v && config.num_global_key_value_heads
      ? config.num_global_key_value_heads
      : slidingKVHeads;
  const fullHeadDim = config.global_head_dim || slidingHeadDim;
  const fullVHeadDim = fullHeadDim;

  const fullLayerBf16 = fullKVHeads * (fullHeadDim + fullVHeadDim) * BYTES_PER_DTYPE.bf16;
  const fullLayerFp8 = fullKVHeads * (fullHeadDim + fullVHeadDim) * BYTES_PER_DTYPE.fp8;
  const fullLayerFp4 = fullKVHeads * (fullHeadDim + fullVHeadDim) * BYTES_PER_DTYPE.fp4;
  const slidingLayerBf16 =
    slidingKVHeads * (slidingHeadDim + slidingVHeadDim) * BYTES_PER_DTYPE.bf16;
  const slidingLayerFp8 =
    slidingKVHeads * (slidingHeadDim + slidingVHeadDim) * BYTES_PER_DTYPE.fp8;
  const slidingLayerFp4 =
    slidingKVHeads * (slidingHeadDim + slidingVHeadDim) * BYTES_PER_DTYPE.fp4;

  return {
    bf16: numFullLayers * fullLayerBf16 + numSlidingLayers * slidingLayerBf16,
    fp8: numFullLayers * fullLayerFp8 + numSlidingLayers * slidingLayerFp8,
    fp4: numFullLayers * fullLayerFp4 + numSlidingLayers * slidingLayerFp4,
    nativeKvDtype: config.kv_dtype ?? "fp8",
    useMLA: false,
    slidingWindow: getSlidingWindow(config),
    numLayers,
    kvHeads: Math.max(fullKVHeads, slidingKVHeads),
    headDim: Math.max(fullHeadDim, slidingHeadDim),
    vHeadDim: Math.max(fullVHeadDim, slidingVHeadDim),
    numFullLayers,
    numSlidingLayers,
    numLinearLayers,
    numNoAttentionLayers,
    hasHybrid: numSlidingLayers > 0 || numLinearLayers > 0 || numNoAttentionLayers > 0,
    hasHybridLinear: numLinearLayers > 0,
    maxCtx: config.max_position_embeddings || 262144,
    fixedPerRequest: 0,
    perLayerKVBytes: {
      full: { bf16: fullLayerBf16, fp8: fullLayerFp8, fp4: fullLayerFp4 },
      sliding: { bf16: slidingLayerBf16, fp8: slidingLayerFp8, fp4: slidingLayerFp4 },
    },
  };
}

function calculateMiniMaxM3KVCache(config: ModelArchitecture): KvCacheResult {
  const numLayers = config.num_hidden_layers || 60;
  const numKVHeads = config.num_key_value_heads || config.num_attention_heads || 4;
  const headDim = config.head_dim || 128;
  const vHeadDim = config.v_head_dim || headDim;
  const sparseConfig = config.sparse_attention_config;
  const sparseFrequency = sparseConfig?.sparse_attention_freq || [];
  const disableIndexValue = sparseConfig?.sparse_disable_index_value || [];
  const sparseLayerIds = Array.from({ length: numLayers }, (_, layerId) => layerId).filter(
    (layerId) => (sparseFrequency[layerId] ?? 0) !== 0,
  );
  const denseLayers = numLayers - sparseLayerIds.length;
  const indexDim = sparseConfig?.sparse_index_dim || 128;
  const indexKOnlyLayers = sparseLayerIds.filter(
    (layerId) => (disableIndexValue[layerId] ?? 0) !== 0,
  ).length;
  const indexKVLayers = sparseLayerIds.length - indexKOnlyLayers;
  const mainElementsPerToken = numLayers * numKVHeads * (headDim + vHeadDim);
  // sparse_num_index_heads is the number of index query heads. SGLang stores
  // one shared index K head, plus an optional index V head, per sparse layer.
  const indexElementsPerToken = indexDim * (indexKOnlyLayers + 2 * indexKVLayers);
  const fp4BytesPerElement = config.kv_dtype === "fp4"
    ? BYTES_PER_DTYPE.fp4 + BYTES_PER_DTYPE.fp8 / 16 // NVFP4 stores one FP8 scale per 16 values.
    : BYTES_PER_DTYPE.fp4;
  const mainCacheBytesPerToken = {
    bf16: mainElementsPerToken * BYTES_PER_DTYPE.bf16,
    fp8: mainElementsPerToken * BYTES_PER_DTYPE.fp8,
    fp4: mainElementsPerToken * fp4BytesPerElement,
  };
  const indexCacheBytesPerToken = {
    bf16: indexElementsPerToken * BYTES_PER_DTYPE.bf16,
    fp8: indexElementsPerToken * BYTES_PER_DTYPE.fp8,
    fp4: indexElementsPerToken * fp4BytesPerElement,
  };

  return {
    bf16: mainCacheBytesPerToken.bf16 + indexCacheBytesPerToken.bf16,
    fp8: mainCacheBytesPerToken.fp8 + indexCacheBytesPerToken.fp8,
    fp4: mainCacheBytesPerToken.fp4 + indexCacheBytesPerToken.fp4,
    nativeKvDtype: config.kv_dtype ?? "fp8",
    useMLA: false,
    useMSA: true,
    slidingWindow: null,
    numLayers,
    kvHeads: numKVHeads,
    headDim,
    vHeadDim,
    numFullLayers: denseLayers,
    numSlidingLayers: 0,
    numLinearLayers: 0,
    numNoAttentionLayers: 0,
    hasHybrid: false,
    hasHybridLinear: false,
    maxCtx: config.max_position_embeddings || 1048576,
    fixedPerRequest: 0,
    miniMaxM3: {
      denseLayers,
      sparseLayers: sparseLayerIds.length,
      indexKOnlyLayers,
      indexKVLayers,
      mainCacheBytesPerToken,
      indexCacheBytesPerToken,
    },
  };
}

function calculateMamba2StateBytesPerLayer(config: ModelArchitecture, bytesPerElement: number): number {
  const numHeads = config.mamba_num_heads || 128;
  const headDim = config.mamba_head_dim || 64;
  const stateSize = config.ssm_state_size || 128;
  const nGroups = config.n_groups || 1;
  const convKernel = config.conv_kernel || 4;
  const intermediateSize = numHeads * headDim;

  const convDim = intermediateSize + 2 * nGroups * stateSize;
  const convStateElements = convDim * Math.max(0, convKernel - 1);
  const temporalStateElements = numHeads * headDim * stateSize;
  return (convStateElements + temporalStateElements) * bytesPerElement;
}

function getLinearStatePerLayer(
  config: ModelArchitecture,
  dtype: KvDtype,
): number | undefined {
  const explicit =
    dtype === "bf16" ? config.linear_state_per_layer_bf16 : config.linear_state_per_layer_fp8;
  if (explicit !== undefined) return explicit;
  if (config.linear_state_per_layer !== undefined) return config.linear_state_per_layer;
  if (isNemotronH(config)) return calculateMamba2StateBytesPerLayer(config, BYTES_PER_DTYPE[dtype]);
  return undefined;
}

export function calculateKVCache(rawConfig: ModelArchitecture): KvCacheResult {
  const config = expandLayerPattern(rawConfig);
  const cacheProfile = config.cache_profile;
  if (!cacheProfile) {
    if (isDeepSeekV4(config)) return calculateDeepSeekV4KVCache(config);
    if (isGemma4(config)) return calculateGemma4KVCache(config);
    if (isMiniMaxM3(config)) return calculateMiniMaxM3KVCache(config);
  }

  const numLayers = config.num_hidden_layers || 32;
  const useMLA = isMLA(config);
  const slidingWindow = getSlidingWindow(config);
  const layerTypes = config.layer_types || null;

  let bf16: number;
  let fp8: number;
  let fp4: number;
  let kvHeads: number;
  let headDim: number;
  let vHeadDim: number;
  let numFullLayers = numLayers;
  let numSlidingLayers = 0;
  let numLinearLayers = 0;
  let numNoAttentionLayers = 0;

  if (layerTypes) {
    numFullLayers = layerTypes.filter((type) => type === "full_attention").length;
    numSlidingLayers = layerTypes.filter((type) => type === "sliding_attention").length;
    numLinearLayers = layerTypes.filter((type) => type === "linear_attention").length;
    numNoAttentionLayers = layerTypes.filter((type) => type === "mlp").length;
  }

  const tokenKVLayers = layerTypes ? numFullLayers + numSlidingLayers : numLayers;

  if (useMLA) {
    const kvLoraRank = config.kv_lora_rank || 512;
    const qkRopeHeadDim = config.qk_rope_head_dim ?? 64;
    const latentDim = kvLoraRank + qkRopeHeadDim;
    const mlaCacheDtype = config.mla_kv_dtype;
    bf16 = tokenKVLayers * latentDim * BYTES_PER_DTYPE[mlaCacheDtype || "bf16"];
    fp8 = tokenKVLayers * latentDim * BYTES_PER_DTYPE[mlaCacheDtype || "fp8"];
    fp4 = tokenKVLayers * latentDim * BYTES_PER_DTYPE[mlaCacheDtype || "fp4"];
    kvHeads = 1;
    headDim = latentDim;
    vHeadDim = latentDim;
  } else {
    const numKVHeads = config.num_key_value_heads || config.num_attention_heads || 32;
    const defaultHeadDim = config.hidden_size
      ? Math.floor(config.hidden_size / (config.num_attention_heads || 32))
      : 128;
    headDim = config.head_dim || defaultHeadDim;
    vHeadDim = config.v_head_dim || headDim;
    bf16 = tokenKVLayers * numKVHeads * (headDim + vHeadDim) * BYTES_PER_DTYPE.bf16;
    fp8 = tokenKVLayers * numKVHeads * (headDim + vHeadDim) * BYTES_PER_DTYPE.fp8;
    fp4 = tokenKVLayers * numKVHeads * (headDim + vHeadDim) * BYTES_PER_DTYPE.fp4;
    kvHeads = numKVHeads;
  }

  const nsaIndexBytes = config.nsa_index_bytes_per_layer || 0;
  bf16 += numLayers * nsaIndexBytes;
  fp8 += numLayers * nsaIndexBytes;
  fp4 += numLayers * nsaIndexBytes;

  const fixedPerLayerBf16 = getLinearStatePerLayer(config, "bf16");
  const fixedPerLayerFp8 = getLinearStatePerLayer(config, "fp8");
  const fixedPerLayerFp4 = getLinearStatePerLayer(config, "fp4");
  if (cacheProfile) {
    bf16 = cacheProfile.segments.reduce(
      (total, segment) => total + segment.bytesPerState.bf16 / (segment.tokensPerState ?? 1),
      0,
    );
    fp8 = cacheProfile.segments.reduce(
      (total, segment) => total + segment.bytesPerState.fp8 / (segment.tokensPerState ?? 1),
      0,
    );
    fp4 = cacheProfile.segments.reduce(
      (total, segment) => total + (segment.bytesPerState.fp4 ?? segment.bytesPerState.fp8) / (segment.tokensPerState ?? 1),
      0,
    );
  }
  const fixedPerRequestByDtype =
    cacheProfile ? cacheProfile.fixedBytes : numLinearLayers > 0
      ? {
          bf16: fixedPerLayerBf16 !== undefined ? numLinearLayers * fixedPerLayerBf16 : 0,
          fp8: fixedPerLayerFp8 !== undefined ? numLinearLayers * fixedPerLayerFp8 : 0,
          fp4: fixedPerLayerFp4 !== undefined ? numLinearLayers * fixedPerLayerFp4 : 0,
        }
      : undefined;
  const fixedPerRequest = fixedPerRequestByDtype?.fp8 ?? fixedPerRequestByDtype?.bf16 ?? 0;

  return {
    bf16,
    fp8,
    fp4,
    nativeKvDtype: config.kv_dtype ?? (config.mla_kv_dtype === "fp4" ? "fp4" : "fp8"),
    useMLA,
    slidingWindow,
    numLayers,
    kvHeads,
    headDim,
    vHeadDim,
    numFullLayers,
    numSlidingLayers,
    numLinearLayers,
    numNoAttentionLayers,
    hasHybrid: layerTypes !== null && (numSlidingLayers > 0 || numLinearLayers > 0),
    hasHybridLinear: layerTypes !== null && numLinearLayers > 0,
    maxCtx: config.max_position_embeddings || 32768,
    fixedPerRequest,
    fixedPerRequestByDtype,
    cacheProfile,
  };
}

function getFixedPerRequest(result: KvCacheResult, dtype: KvDtype): number {
  return result.fixedPerRequestByDtype?.[dtype] ?? result.fixedPerRequest ?? 0;
}

export function getKVCacheAtSeqLen(result: KvCacheResult, seqLen: number, dtype: KvDtype): number {
  const bytesPerElement = BYTES_PER_DTYPE[dtype];
  const fixed = getFixedPerRequest(result, dtype);

  if (result.cacheProfile) {
    return result.cacheProfile.segments.reduce((bytes, segment) => {
      const tokens = Math.min(seqLen, segment.window ?? seqLen);
      return bytes + Math.ceil(tokens / (segment.tokensPerState ?? 1)) *
        (segment.bytesPerState[dtype] ?? segment.bytesPerState.fp8);
    }, fixed);
  }

  if (result.hasHybrid && result.slidingWindow) {
    const uniformBytesPerLayerPerToken =
      result.kvHeads * (result.headDim + result.vHeadDim) * bytesPerElement;
    const fullBytesPerLayerPerToken =
      result.perLayerKVBytes?.full?.[dtype] ?? uniformBytesPerLayerPerToken;
    const slidingBytesPerLayerPerToken =
      result.perLayerKVBytes?.sliding?.[dtype] ?? uniformBytesPerLayerPerToken;

    const slidingContrib =
      result.numSlidingLayers * slidingBytesPerLayerPerToken * Math.min(seqLen, result.slidingWindow);
    const fullContrib = result.numFullLayers * fullBytesPerLayerPerToken * seqLen;
    return slidingContrib + fullContrib + fixed;
  }

  const bytesPerToken = result[dtype];
  if (result.slidingWindow && seqLen > result.slidingWindow) {
    return bytesPerToken * result.slidingWindow + fixed;
  }
  return bytesPerToken * seqLen + fixed;
}

export function estimateAttentionParamsB(rawConfig: ModelArchitecture): number {
  const config = expandLayerPattern(rawConfig);
  if (config.attention_params_b !== undefined) return config.attention_params_b;
  const hidden = config.hidden_size;
  const heads = config.num_attention_heads;
  if (!hidden || !heads) return 0;
  const headDim = config.head_dim || hidden / heads;
  const layerTypes = config.layer_types ??
    Array<LayerType>(config.num_hidden_layers ?? 0).fill("full_attention");

  const params = layerTypes.reduce((total, layer) => {
    if (layer === "linear_attention") return total + (config.linear_attention_params_per_layer ?? 0);
    if (layer !== "full_attention" && layer !== "sliding_attention") return total;
    const sliding = layer === "sliding_attention";
    const qHeads = (sliding ? config.swa_num_attention_heads : undefined) ?? heads;
    const qRank = config.q_lora_rank;
    if ((isDeepSeekV4(config) || config.model_type === "deepseek_v41_text") && qRank && config.o_lora_rank) {
      return total + hidden * (qRank + headDim) + qRank * qHeads * headDim +
        config.o_lora_rank * (qHeads * headDim + hidden * (config.o_groups ?? 1));
    }
    if (isMLA(config)) {
      const ropeDim = config.qk_rope_head_dim ?? 64;
      const nopeDim = config.qk_nope_head_dim ?? headDim;
      const valueDim = config.v_head_dim ?? headDim;
      const kvRank = config.kv_lora_rank ?? 512;
      const query = qRank ? hidden * qRank + qRank * qHeads * (nopeDim + ropeDim)
        : hidden * qHeads * (nopeDim + ropeDim);
      return total + query + hidden * (kvRank + ropeDim) +
        kvRank * qHeads * (nopeDim + valueDim) + hidden * qHeads * valueDim;
    }
    const kvHeads = (sliding ? config.swa_num_key_value_heads : config.num_global_key_value_heads) ??
      config.num_key_value_heads ?? qHeads;
    const kDim = (sliding ? config.swa_head_dim : config.global_head_dim) ?? headDim;
    const vDim = (sliding ? config.swa_v_head_dim : undefined) ?? config.v_head_dim ?? kDim;
    const kvProjection = kvHeads * (kDim + (!sliding && config.attention_k_eq_v ? 0 : vDim));
    const outputGate = config.attention_output_gate ? qHeads * vDim : 0;
    return total + hidden * (qHeads * (kDim + vDim) + kvProjection + outputGate);
  }, 0);
  return params / 1e9;
}

export function getCapacity(
  config: ModelArchitecture,
  result: KvCacheResult,
  scenario: CapacityScenario,
): CapacityResult | null {
  if (config.total_params_b === undefined && config.checkpoint_weight_bytes === undefined) return null;

  const numGpus = Math.max(1, scenario.numGpus);
  const gpuMemoryBytes = scenario.gpuMemoryGB * 1024 ** 3;
  const usableGpuMemoryBytes = gpuMemoryBytes * scenario.memoryUtilization;
  const dp = Math.min(numGpus, Math.max(1, scenario.attentionDpSize ?? numGpus));
  const tp = numGpus / dp;
  const fixedWeights = config.fixed_weight_storage;
  const quantizableParamsB = (config.total_params_b ?? 0) - (fixedWeights?.params_b ?? 0);
  const weightDtype = config.weight_dtype ?? "nvfp4";
  const weightBytesTotal =
    config.checkpoint_weight_bytes ??
    (quantizableParamsB * 1e9 * WEIGHT_BYTES[weightDtype] + (fixedWeights?.bytes ?? 0));
  const attentionWeightBytes = Math.min(weightBytesTotal, config.attention_weight_bytes ??
    estimateAttentionParamsB(config) * 1e9 * WEIGHT_BYTES[config.attention_weight_dtype ?? weightDtype]);
  const attentionWeightBytesPerGpu = attentionWeightBytes;
  const weightBytesPerGpu =
    (weightBytesTotal - attentionWeightBytes) / numGpus + attentionWeightBytesPerGpu;
  const kvBytesPerRequestTotal = getKVCacheAtSeqLen(result, scenario.seqLen, result.nativeKvDtype);
  const kvBytesPerRequestPerGpu = kvBytesPerRequestTotal / tp;
  const availableBytesPerGpu = Math.max(0, usableGpuMemoryBytes - weightBytesPerGpu);
  const g2AvailableBytesPerGpu = scenario.cpuMemoryGBPerGpu * 1024 ** 3 * scenario.memoryUtilization;
  const storesSessions = weightBytesPerGpu <= usableGpuMemoryBytes && kvBytesPerRequestTotal > 0;
  const maxSessionsG1 = storesSessions
    ? dp * Math.floor((availableBytesPerGpu * tp) / kvBytesPerRequestTotal) : 0;
  const maxSessionsG1G2 = storesSessions
    ? dp * Math.floor(((availableBytesPerGpu + g2AvailableBytesPerGpu) * tp) / kvBytesPerRequestTotal) : 0;

  return {
    maxRequests: maxSessionsG1G2,
    maxSessionsG1,
    maxSessionsG1G2,
    gpuMemoryBytes,
    usableGpuMemoryBytes,
    weightBytesTotal,
    weightBytesPerGpu,
    attentionWeightBytesPerGpu,
    kvBytesPerRequestTotal,
    kvBytesPerRequestPerGpu,
    availableBytesPerGpu,
    g2AvailableBytesPerGpu,
  };
}

export function getModelType(result: KvCacheResult): { label: string; className: string } {
  if (result.deepseekV4) return { label: "DSV4", className: "badge-mla" };
  if (result.useMSA) return { label: "MSA", className: "badge-msa" };
  if (result.hasHybridLinear) return { label: "Hybrid-Lin", className: "badge-hyb" };
  if (result.useMLA) return { label: "MLA", className: "badge-mla" };
  if (result.hasHybrid) return { label: "Hybrid-SWA", className: "badge-swa" };
  if (result.slidingWindow) return { label: "SWA", className: "badge-swa" };
  return { label: "MHA", className: "badge-mha" };
}
