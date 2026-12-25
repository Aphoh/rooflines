export type KvDtype = "bf16" | "fp8" | "fp4";
export type WeightDtype = "fp16" | "bf16" | "fp8" | "mxfp8" | "nvfp4" | "mxfp4";
export type LayerType = "full_attention" | "sliding_attention" | "linear_attention" | "mlp";

export interface LayerPattern {
  sequence: LayerType[];
  repeat: number;
  suffix?: LayerType[];
}

export interface CacheSegment {
  bytesPerState: Record<"bf16" | "fp8", number> & { fp4?: number };
  tokensPerState?: number;
  window?: number;
}

export interface CacheProfile {
  segments: CacheSegment[];
  fixedBytes?: Record<"bf16" | "fp8", number> & { fp4?: number };
}

export interface ModelArchitecture {
  architectures?: string[];
  model_type?: string;
  text_config?: ModelArchitecture;
  num_hidden_layers?: number;
  num_attention_heads?: number;
  num_key_value_heads?: number;
  num_global_key_value_heads?: number;
  head_dim?: number;
  global_head_dim?: number;
  v_head_dim?: number;
  hidden_size?: number;
  attention_k_eq_v?: boolean;
  attention_output_gate?: boolean;
  index_head_dim?: number;
  index_n_heads?: number;
  index_topk?: number;
  max_position_embeddings?: number;
  sliding_window?: number | Array<number | null>;
  use_sliding_window?: boolean;
  layer_types?: LayerType[];
  layer_pattern?: LayerPattern;
  hybrid_layer_pattern?: number[];
  hybrid_override_pattern?: string;
  kv_lora_rank?: number;
  q_lora_rank?: number;
  o_lora_rank?: number;
  o_groups?: number;
  qk_nope_head_dim?: number;
  qk_rope_head_dim?: number;
  kv_dtype?: "fp8" | "fp4";
  /** Physical dtype used for MLA KV pages when it differs from the nominal precision. */
  mla_kv_dtype?: KvDtype;
  sliding_window_size?: number;
  swa_head_dim?: number;
  swa_v_head_dim?: number;
  swa_num_attention_heads?: number;
  swa_num_key_value_heads?: number;
  compress_ratios?: number[];
  deepseek_v4?: {
    cache_block_size?: number;
    cache_token_bytes?: number;
    cache_alignment?: number;
    include_indexer_cache?: boolean;
    include_fixed_raw_caches?: boolean;
  };
  nsa_index_bytes_per_layer?: number;
  linear_attention_params_per_layer?: number;
  linear_state_per_layer?: number;
  linear_state_per_layer_bf16?: number;
  linear_state_per_layer_fp8?: number;
  n_groups?: number;
  mamba_num_heads?: number;
  mamba_head_dim?: number;
  ssm_state_size?: number;
  conv_kernel?: number;
  sparse_attention_config?: {
    use_sparse_attention?: boolean;
    sparse_index_dim?: number;
    sparse_num_index_heads?: number;
    sparse_topk_blocks?: number;
    sparse_block_size?: number;
    sparse_disable_index_value?: number[];
    sparse_score_type?: string;
    sparse_init_block?: number;
    sparse_local_block?: number;
    sparse_attention_freq?: number[];
  };
  total_params_b?: number;
  active_params_b?: number;
  weight_dtype?: WeightDtype;
  attention_weight_dtype?: WeightDtype;
  attention_params_b?: number;
  attention_weight_bytes?: number;
  checkpoint_weight_bytes?: number;
  fixed_weight_storage?: { params_b: number; bytes: number };
  cache_profile?: CacheProfile;
}

export interface ManualModel {
  name: string;
  configSource?: string;
  aa?: {
    id?: string;
    slug?: string;
    aliases?: string[];
  };
  artificialAnalysisFallback?: ArtificialAnalysisBenchmark;
  architecture: ModelArchitecture;
}

export interface ArtificialAnalysisBenchmark {
  id: string;
  name: string;
  slug: string;
  creator?: {
    id?: string;
    name?: string;
    slug?: string;
  };
  intelligenceIndex?: number;
  codingIndex?: number;
  mathIndex?: number;
  /** USD to run the Artificial Analysis Intelligence Index benchmark suite. */
  totalSuiteCostUsd?: number;
  priceBlendedUsdPer1MTokens?: number;
  priceInputUsdPer1MTokens?: number;
  priceOutputUsdPer1MTokens?: number;
  meanOutputTokensPerSecond?: number;
  meanTimeToFirstTokenSeconds?: number;
  meanTimeToFirstAnswerTokenSeconds?: number;
}

export type BenchmarkVersion = "5.1" | "5.0";

export interface NormalizedModel {
  name: string;
  architecture: ModelArchitecture;
  artificialAnalysisByVersion: Record<BenchmarkVersion, ArtificialAnalysisBenchmark | null>;
}

export interface ModelsDataset {
  generatedAt: string | null;
  defaults: {
    seqLen: number;
    gpuMemoryGB: number;
    cpuMemoryGBPerGpu: number;
    numGpus: number;
    memoryUtilization: number;
  };
  artificialAnalysisByVersion: Record<BenchmarkVersion, {
    source: string;
    attributionUrl: string;
    fetchedAt: string | null;
    modelCount: number;
    matchedModelCount: number;
    promptOptions?: unknown;
  }>;
  models: NormalizedModel[];
}

export interface KvCacheResult {
  bf16: number;
  fp8: number;
  fp4: number;
  nativeKvDtype: "fp8" | "fp4";
  useMLA: boolean;
  slidingWindow: number | null;
  numLayers: number;
  kvHeads: number;
  headDim: number;
  vHeadDim: number;
  numFullLayers: number;
  numSlidingLayers: number;
  numLinearLayers: number;
  numNoAttentionLayers: number;
  hasHybrid: boolean;
  hasHybridLinear: boolean;
  useMSA?: boolean;
  maxCtx: number;
  fixedPerRequest: number;
  fixedPerRequestByDtype?: Partial<Record<KvDtype, number>>;
  cacheProfile?: CacheProfile;
  perLayerKVBytes?: {
    full?: Partial<Record<KvDtype, number>>;
    sliding?: Partial<Record<KvDtype, number>>;
  };
  deepseekV4?: {
    c4Layers: number;
    c128Layers: number;
    swaOnlyLayers: number;
    mainCacheBytesPerToken: number;
    indexerCacheBytesPerToken: number;
    fixedSwaBytesPerRequest: number;
    fixedCompressorBytesPerRequest: number;
  };
  miniMaxM3?: {
    denseLayers: number;
    sparseLayers: number;
    indexKOnlyLayers: number;
    indexKVLayers: number;
    mainCacheBytesPerToken: Record<KvDtype, number>;
    indexCacheBytesPerToken: Record<KvDtype, number>;
  };
}

export interface CapacityScenario {
  seqLen: number;
  gpuMemoryGB: number;
  cpuMemoryGBPerGpu: number;
  numGpus: number;
  attentionDpSize?: number;
  memoryUtilization: number;
}

export interface CapacityResult {
  maxRequests: number;
  maxSessionsG1: number;
  maxSessionsG1G2: number;
  gpuMemoryBytes: number;
  usableGpuMemoryBytes: number;
  weightBytesTotal: number;
  weightBytesPerGpu: number;
  attentionWeightBytesPerGpu: number;
  kvBytesPerRequestTotal: number;
  kvBytesPerRequestPerGpu: number;
  availableBytesPerGpu: number;
  g2AvailableBytesPerGpu: number;
}
