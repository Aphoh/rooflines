import { describe, expect, test } from "bun:test";
import manualModels from "../data/models.manual.json";
import { BYTES_PER_DTYPE, calculateKVCache, estimateAttentionParamsB, getCapacity, getKVCacheAtSeqLen } from "./kv";
import type { ModelArchitecture } from "./types";

describe("KV cache math", () => {
  test.each([
    ["Qwen4-35B-A3B", 10880, 1491106832, 113646523896],
    ["Tencent-Hy4.1-Flash", 24960, 1015529472, 440533691524],
    ["Inkling-2-Mini", 98304, 2236481536, 19525870752],
    ["Beam-1.0", 106496, 2461007872, 1002663700352],
    ["Nemotron-3.5-Super-VL", 4096, 707100672, 248906833960],
    ["Nemotron-Labs-Cascade-3-30B-A3B", 3072, 451735552, 63155886464],
    ["Muse-Glimmer-1.5-30B", 43680, 572522496, 17401429896],
    ["K2-Horizon-375B-A23B", 124928, 16374562816, 758334318336],
    ["Command-A+", 65536, 2348810240, 437500555744],
    ["MiniCPM5-15B-A2.5B", 14336, 1879048192, 30005121920],
    ["Ling-3.2-Air", 4032, 604463104, 129263339472],
    ["Ling-3.3-Flash", 5481, 991954944, 566654500960],
  ])("uses the curated KV and checkpoint sizes for %s", (name: string, bytesPerToken: number, kvBytes: number, weightBytes: number) => {
    const model = manualModels.find((entry) => entry.name === name);
    if (!model) throw new Error(`Missing model ${name}`);
    const architecture = model.architecture as ModelArchitecture;
    const result = calculateKVCache(architecture);
    expect(result[result.nativeKvDtype]).toBe(bytesPerToken);
    expect(getKVCacheAtSeqLen(result, 131072, result.nativeKvDtype)).toBe(kvBytes);
    expect(getCapacity(architecture, result, {
      seqLen: 131072, gpuMemoryGB: 288, cpuMemoryGBPerGpu: 240, numGpus: 72, memoryUtilization: 0.9,
    })?.weightBytesTotal).toBe(weightBytes);
  });

  test("includes Glimmer's text attention output gate in replicated weights", () => {
    const model = manualModels.find((entry) => entry.name === "Muse-Glimmer-1.5-30B");
    if (!model) throw new Error("Missing Muse Glimmer 1.5");
    expect(estimateAttentionParamsB(model.architecture as ModelArchitecture)).toBe(4.4302336);
  });

  test.each([
    ["Ling-3.3-Flash", 13_574_279_808],
  ])("replicates the checkpoint's KDA and full attention weights for %s", (name: string, bytes: number) => {
    const model = manualModels.find((entry) => entry.name === name);
    if (!model) throw new Error(`Missing ${name}`);
    const architecture = model.architecture as ModelArchitecture;
    expect(getCapacity(architecture, calculateKVCache(architecture), {
      seqLen: 131072, gpuMemoryGB: 288, cpuMemoryGBPerGpu: 240, numGpus: 72, memoryUtilization: 0.9,
    })?.attentionWeightBytesPerGpu).toBe(bytes);
  });

  test("bounds the GLM-5.4 second-pass KV without replicating its shared weights twice", () => {
    const model = manualModels.find((entry) => entry.name === "GLM-5.4");
    if (!model) throw new Error("Missing GLM-5.4");
    const architecture = model.architecture as ModelArchitecture;
    const result = calculateKVCache(architecture);
    expect(result.nativeKvDtype).toBe("fp4");
    expect(result.fixedPerRequest).toBe(0);
    expect(getKVCacheAtSeqLen(result, 0, "fp8")).toBe(0);
    expect(getKVCacheAtSeqLen(result, 128, "fp8")).toBe(8_169_984);
    expect(getKVCacheAtSeqLen(result, 129, "fp8")).toBe(8_217_684);
    expect(getKVCacheAtSeqLen(result, 0, "fp4")).toBe(0);
    expect(getKVCacheAtSeqLen(result, 128, "fp4")).toBe(5_130_752);
    expect(getKVCacheAtSeqLen(result, 129, "fp4")).toBe(5_160_980);
    expect(getKVCacheAtSeqLen(result, 100_000, result.nativeKvDtype) / 100_000).toBe(30_240.61568);
    expect(getKVCacheAtSeqLen(result, 131_072, "bf16")).toBe(12_145_065_984);
    expect(getKVCacheAtSeqLen(result, 131_072, "fp4")).toBe(3_963_305_984);
    expect(estimateAttentionParamsB(architecture)).toBe(13.068542208);
    const capacity = getCapacity(architecture, result, {
      seqLen: 131_072, gpuMemoryGB: 288, cpuMemoryGBPerGpu: 240, numGpus: 72, memoryUtilization: 0.9,
    });
    expect(capacity?.kvBytesPerRequestTotal).toBe(3_963_305_984);
    expect(capacity?.weightBytesTotal).toBe(780_221_386_756);
    expect(capacity?.attentionWeightBytesPerGpu).toBe(13_481_132_544);
  });

  test("accounts for paged compressed, sliding, and fixed cache state independently", () => {
    const result = calculateKVCache({
      num_hidden_layers: 3,
      layer_types: ["full_attention", "sliding_attention", "linear_attention"],
      sliding_window: 8,
      cache_profile: {
        segments: [
          { bytesPerState: { bf16: 80, fp8: 40 } },
          { bytesPerState: { bf16: 20, fp8: 10 }, window: 8 },
          { bytesPerState: { bf16: 12, fp8: 12 }, tokensPerState: 4 },
        ],
        fixedBytes: { bf16: 100, fp8: 100 },
      },
    });

    expect(result.bf16).toBe(103);
    expect(result.fp8).toBe(53);
    expect(getKVCacheAtSeqLen(result, 7, "bf16")).toBe(824);
    expect(getKVCacheAtSeqLen(result, 9, "fp8")).toBe(576);
  });

  test("calculates MLA bytes per token", () => {
    const result = calculateKVCache({
      architectures: ["DeepseekV3ForCausalLM"],
      num_hidden_layers: 61,
      kv_lora_rank: 512,
      qk_rope_head_dim: 64,
    });

    expect(result.bf16).toBe(70272);
    expect(result.fp8).toBe(35136);
  });

  test("counts Xing4.1 Flash's MLA cache and 12 shared-index owners", () => {
    const model = manualModels.find(({ name }) => name === "Xing4.1-Flash");
    if (!model) throw new Error("Missing Xing4.1-Flash");
    const architecture = model.architecture as ModelArchitecture;
    const result = calculateKVCache(architecture);
    expect(result.useMLA).toBe(true);
    expect(result.nativeKvDtype).toBe("fp8");
    expect(result.numLayers).toBe(45);
    expect(result.maxCtx).toBe(1_048_576);
    expect(result.bf16).toBe(45 * 1152 + 12 * 132);
    expect(result.fp8).toBe(45 * 656 + 12 * 132);
    expect(getKVCacheAtSeqLen(result, 0, result.nativeKvDtype)).toBe(0);
    expect(getKVCacheAtSeqLen(result, result.maxCtx, result.nativeKvDtype)).toBe(32_614_907_904);
    expect(estimateAttentionParamsB(architecture)).toBe(6.02337792);
    const capacity = getCapacity(architecture, result, {
      seqLen: 131072, gpuMemoryGB: 288, cpuMemoryGBPerGpu: 240, numGpus: 72, memoryUtilization: 0.9,
    });
    expect(capacity?.weightBytesTotal).toBe(572_303_876_096);
    expect(capacity?.attentionWeightBytesPerGpu).toBe(12_046_755_840);
    expect(capacity?.kvBytesPerRequestTotal).toBe(4_076_863_488);
  });

  test("calculates DeepSeek V4 Pro compressed cache and fixed raw cache bytes", () => {
    const architecture: ModelArchitecture = {
      architectures: ["DeepseekV4ForCausalLM"],
      model_type: "deepseek_v4",
      num_hidden_layers: 61,
      num_attention_heads: 128,
      num_key_value_heads: 1,
      head_dim: 512,
      index_head_dim: 128,
      qk_rope_head_dim: 64,
      sliding_window: 128,
      max_position_embeddings: 1048576,
      compress_ratios: Array.from({ length: 61 }, (_, index) =>
        index < 2 || index % 2 === 1 ? 128 : 4,
      ),
    };

    const result = calculateKVCache(architecture);

    expect(result.deepseekV4).toMatchObject({
      c4Layers: 30,
      c128Layers: 31,
      swaOnlyLayers: 0,
      mainCacheBytesPerToken: 4596.75,
      indexerCacheBytesPerToken: 1012.5,
      fixedSwaBytesPerRequest: 4567680,
      fixedCompressorBytesPerRequest: 18772992,
    });
    expect(result.fp8).toBe(5609.25);
    expect(result.bf16).toBe(5609.25);
    expect(result.fixedPerRequest).toBe(23340672);
    expect(getKVCacheAtSeqLen(result, 100000, "fp8")).toBe(584265672);
  });

  test("calculates DeepSeek V4 Flash compressed cache and fixed raw cache bytes", () => {
    const architecture: ModelArchitecture = {
      architectures: ["DeepseekV4ForCausalLM"],
      model_type: "deepseek_v4",
      num_hidden_layers: 43,
      num_attention_heads: 64,
      num_key_value_heads: 1,
      head_dim: 512,
      index_head_dim: 128,
      qk_rope_head_dim: 64,
      sliding_window: 128,
      max_position_embeddings: 1048576,
      compress_ratios: Array.from({ length: 43 }, (_, index) =>
        index < 2 ? 0 : index % 2 === 0 ? 4 : 128,
      ),
    };

    const result = calculateKVCache(architecture);

    expect(result.deepseekV4).toMatchObject({
      c4Layers: 21,
      c128Layers: 20,
      swaOnlyLayers: 2,
      mainCacheBytesPerToken: 3206.25,
      indexerCacheBytesPerToken: 708.75,
      fixedSwaBytesPerRequest: 3219840,
      fixedCompressorBytesPerRequest: 12248064,
    });
    expect(result.fp8).toBe(3915);
    expect(result.bf16).toBe(3915);
    expect(result.fixedPerRequest).toBe(15467904);
    expect(getKVCacheAtSeqLen(result, 100000, "fp8")).toBe(406967904);
  });

  test("calculates MLA bytes only for full-attention layers in Kimi Linear style hybrids", () => {
    const result = calculateKVCache({
      architectures: ["KimiLinearForCausalLM"],
      num_hidden_layers: 4,
      kv_lora_rank: 512,
      qk_rope_head_dim: 64,
      layer_types: ["linear_attention", "full_attention", "linear_attention", "full_attention"],
      linear_state_per_layer: 1000,
    });

    expect(result.bf16).toBe(2 * (512 + 64) * 2);
    expect(result.fp8).toBe(2 * (512 + 64));
    expect(result.fixedPerRequest).toBe(2000);
    expect(getKVCacheAtSeqLen(result, 100, "fp8")).toBe(2 * (512 + 64) * 100 + 2000);
  });

  test("uses FP8 MLA pages and BF16 KDA states for Kimi K3", () => {
    const kdaStatePerLayerBf16 =
      (96 * 128 * 128 + (4 - 1) * 3 * 96 * 128) * BYTES_PER_DTYPE.bf16;
    const result = calculateKVCache({
      architectures: ["KimiK3ForConditionalGeneration"],
      model_type: "kimi_k3",
      num_hidden_layers: 93,
      num_attention_heads: 96,
      kv_lora_rank: 512,
      qk_rope_head_dim: 64,
      max_position_embeddings: 1048576,
      mla_kv_dtype: "fp8",
      layer_pattern: {
        sequence: ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        repeat: 23,
        suffix: ["full_attention"],
      },
      linear_state_per_layer_bf16: kdaStatePerLayerBf16,
      linear_state_per_layer_fp8: kdaStatePerLayerBf16,
    });

    expect(result).toMatchObject({
      useMLA: true,
      numFullLayers: 24,
      numLinearLayers: 69,
      bf16: 13824,
      fp8: 13824,
      fixedPerRequestByDtype: {
        bf16: 232316928,
        fp8: 232316928,
      },
    });
    expect(getKVCacheAtSeqLen(result, 100000, "fp8")).toBe(1614716928);
  });

  test("bounds hybrid sliding layers at the sliding window", () => {
    const result = calculateKVCache({
      num_hidden_layers: 4,
      num_attention_heads: 4,
      num_key_value_heads: 2,
      head_dim: 8,
      sliding_window: 128,
      layer_types: ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    });

    const bytesPerLayerTokenFp8 = 2 * 2 * 8;
    const expected =
      2 * bytesPerLayerTokenFp8 * 128 +
      2 * bytesPerLayerTokenFp8 * 1024;

    expect(getKVCacheAtSeqLen(result, 1024, "fp8")).toBe(expected);
  });

  test("calculates asymmetric K/V bytes for MiMo V2 style hybrid attention", () => {
    const result = calculateKVCache({
      architectures: ["MiMoV2ForCausalLM"],
      model_type: "mimo_v2",
      num_hidden_layers: 70,
      num_attention_heads: 128,
      num_key_value_heads: 8,
      head_dim: 192,
      v_head_dim: 128,
      hidden_size: 6144,
      sliding_window_size: 128,
      hybrid_layer_pattern: [
        0, 1, 1, 1, 1, 1, 1,
        0, 1, 1, 1, 1, 1, 1, 1,
        0, 1, 1, 1, 1, 1, 1, 1,
        0, 1, 1, 1, 1, 1, 1, 1,
        0, 1, 1, 1, 1, 1, 1, 1,
        0, 1, 1, 1, 1, 1, 1, 1,
        0, 1, 1, 1, 1, 1, 1, 1,
        0, 1, 1, 1, 1, 1, 1,
        0, 1, 1, 1, 1, 1, 1,
        0,
      ],
    });

    expect(result.numFullLayers).toBe(10);
    expect(result.numSlidingLayers).toBe(60);
    expect(result.vHeadDim).toBe(128);
    expect(result.fp8).toBe(70 * 8 * (192 + 128));
    expect(getKVCacheAtSeqLen(result, 131072, "fp8")).toBe(3375104000);
  });

  test("includes the K-only lightning-indexer cache for MiniMax M3 sparse layers", () => {
    const result = calculateKVCache({
      architectures: ["MiniMaxM3SparseForCausalLM"],
      num_hidden_layers: 60,
      num_attention_heads: 64,
      num_key_value_heads: 4,
      head_dim: 128,
      max_position_embeddings: 1048576,
      sparse_attention_config: {
        sparse_index_dim: 128,
        sparse_attention_freq: [0, 0, 0, ...Array(57).fill(1)],
        sparse_disable_index_value: [0, 0, 0, ...Array(57).fill(1)],
      },
    });

    expect(result.useMSA).toBe(true);
    expect(result.miniMaxM3).toMatchObject({
      denseLayers: 3,
      sparseLayers: 57,
      indexKOnlyLayers: 57,
      indexKVLayers: 0,
      mainCacheBytesPerToken: { bf16: 122880, fp8: 61440 },
      indexCacheBytesPerToken: { bf16: 14592, fp8: 7296 },
    });
    expect(result.bf16).toBe(137472);
    expect(result.fp8).toBe(68736);
    expect(getKVCacheAtSeqLen(result, 131072, "bf16")).toBe(18018729984);
  });

  test("uses native NVFP4 for MiniMax M3.1 Flash attention and index keys", () => {
    const model = manualModels.find(({ name }) => name === "MiniMax-M3.1-Flash");
    if (!model) throw new Error("Missing MiniMax-M3.1-Flash model");
    const result = calculateKVCache(model.architecture as ModelArchitecture);

    expect(result.nativeKvDtype).toBe("fp4");
    expect(result.miniMaxM3).toMatchObject({
      mainCacheBytesPerToken: { fp4: 34560 },
      indexCacheBytesPerToken: { fp4: 4320 },
    });
    expect(result[result.nativeKvDtype]).toBe(38880);
    expect(getKVCacheAtSeqLen(result, 131072, result.nativeKvDtype)).toBe(5096079360);
  });

  test("calculates Gemma 4 mixed full and sliding attention cache bytes", () => {
    const result = calculateKVCache({
      architectures: ["Gemma4ForConditionalGeneration"],
      model_type: "gemma4_text",
      num_hidden_layers: 60,
      num_attention_heads: 32,
      num_key_value_heads: 16,
      num_global_key_value_heads: 4,
      head_dim: 256,
      global_head_dim: 512,
      max_position_embeddings: 262144,
      sliding_window: 1024,
      attention_k_eq_v: true,
      layer_pattern: {
        sequence: [
          "sliding_attention",
          "sliding_attention",
          "sliding_attention",
          "sliding_attention",
          "sliding_attention",
          "full_attention",
        ],
        repeat: 10,
      },
    });

    expect(result.numFullLayers).toBe(10);
    expect(result.numSlidingLayers).toBe(50);
    expect(result.fp8).toBe(450560);
    expect(getKVCacheAtSeqLen(result, 100000, "fp8")).toBe(4515430400);
    expect(getKVCacheAtSeqLen(result, 131072, "fp8")).toBe(5788139520);
  });

  test("calculates Nemotron-H attention KV and Mamba2 fixed request state", () => {
    const result = calculateKVCache({
      architectures: ["NemotronHForCausalLM"],
      model_type: "nemotron_h",
      num_hidden_layers: 88,
      num_attention_heads: 32,
      num_key_value_heads: 2,
      head_dim: 128,
      hybrid_override_pattern:
        "MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEM*EMEMEMEME",
      mamba_num_heads: 128,
      mamba_head_dim: 64,
      ssm_state_size: 128,
      conv_kernel: 4,
      n_groups: 8,
    });

    expect(result.numFullLayers).toBe(8);
    expect(result.numLinearLayers).toBe(40);
    expect(result.numNoAttentionLayers).toBe(40);
    expect(result.fp8).toBe(4096);
    expect(result.bf16).toBe(8192);
    expect(result.fixedPerRequestByDtype?.fp8).toBe(43171840);
    expect(result.fixedPerRequestByDtype?.bf16).toBe(86343680);
    expect(getKVCacheAtSeqLen(result, 100000, "fp8")).toBe(452771840);
    expect(getKVCacheAtSeqLen(result, 131072, "fp8")).toBe(580042752);
  });

  test("shards both weights and KV across the selected GPUs", () => {
    const architecture: ModelArchitecture = {
      num_hidden_layers: 1,
      num_attention_heads: 1,
      num_key_value_heads: 1,
      head_dim: 500,
      total_params_b: 0,
    };
    const result = calculateKVCache(architecture);

    const oneGpu = getCapacity(architecture, result, {
      seqLen: 1000,
      gpuMemoryGB: 1,
      numGpus: 1,
      cpuMemoryGBPerGpu: 0,
      memoryUtilization: 1,
    });
    const eightGpus = getCapacity(architecture, result, {
      seqLen: 1000,
      gpuMemoryGB: 1,
      numGpus: 8,
      attentionDpSize: 1,
      cpuMemoryGBPerGpu: 0,
      memoryUtilization: 1,
    });

    expect(oneGpu).not.toBeNull();
    expect(eightGpus).not.toBeNull();
    expect(eightGpus!.kvBytesPerRequestPerGpu).toBe(oneGpu!.kvBytesPerRequestTotal / 8);
    expect(eightGpus!.maxRequests).toBeGreaterThanOrEqual(oneGpu!.maxRequests * 8);
  });

  test("shards fixed-format weights without applying the selected weight precision to them", () => {
    const architecture: ModelArchitecture = {
      total_params_b: 12,
      fixed_weight_storage: { params_b: 4, bytes: 4.125e9 },
    };
    const result = calculateKVCache(architecture);
    const scenario = {
      seqLen: 1000,
      gpuMemoryGB: 16,
      numGpus: 2,
      cpuMemoryGBPerGpu: 0,
      memoryUtilization: 1,
    } as const;

    const nvfp4 = getCapacity({ ...architecture, weight_dtype: "nvfp4" }, result, scenario);
    const fp16 = getCapacity({ ...architecture, weight_dtype: "fp16" }, result, scenario);
    expect(nvfp4?.weightBytesPerGpu).toBe(4.3025e9);
    expect(fp16?.weightBytesPerGpu).toBe(10.0625e9);
  });

  test("weight sharding can make a model fit when one GPU cannot hold weights", () => {
    const architecture: ModelArchitecture = {
      num_hidden_layers: 1,
      num_attention_heads: 1,
      num_key_value_heads: 1,
      head_dim: 500,
      total_params_b: 8,
      weight_dtype: "fp8",
    };
    const result = calculateKVCache(architecture);

    const oneGpu = getCapacity(architecture, result, {
      seqLen: 1000,
      gpuMemoryGB: 2,
      numGpus: 1,
      cpuMemoryGBPerGpu: 0,
      memoryUtilization: 1,
    });
    const eightGpus = getCapacity(architecture, result, {
      seqLen: 1000,
      gpuMemoryGB: 2,
      numGpus: 8,
      cpuMemoryGBPerGpu: 0,
      memoryUtilization: 1,
    });

    expect(oneGpu!.maxRequests).toBe(0);
    expect(eightGpus!.weightBytesPerGpu).toBe(1e9);
    expect(eightGpus!.maxRequests).toBeGreaterThan(0);
  });

  const scenario = { seqLen: 1024, gpuMemoryGB: 8, cpuMemoryGBPerGpu: 4, numGpus: 4, memoryUtilization: 0.75 };

  test("uses measured checkpoint bytes when known, otherwise the checkpoint format", () => {
    const architecture = { total_params_b: 10, weight_dtype: "mxfp4" } as const;
    const result = calculateKVCache(architecture);
    expect(getCapacity(architecture, result, scenario)?.weightBytesTotal).toBe(5.3e9);
    expect(getCapacity({ ...architecture, checkpoint_weight_bytes: 5.5e9 }, result, scenario)?.weightBytesTotal).toBe(5.5e9);
    expect(getCapacity({}, result, scenario)).toBeNull();
  });

  test("keeps attention projections unsharded at every DP size", () => {
    const architecture: ModelArchitecture = {
      hidden_size: 1024, num_attention_heads: 8, num_key_value_heads: 2, head_dim: 128,
      layer_types: ["full_attention", "sliding_attention", "linear_attention", "mlp"],
      total_params_b: 1, weight_dtype: "fp8",
    };
    const attentionBytes = 2 * 1024 * (2 * 1024 + 2 * 256);
    expect(estimateAttentionParamsB(architecture)).toBe(attentionBytes / 1e9);
    const result = calculateKVCache(architecture);
    const singleGroup = getCapacity(architecture, result, { ...scenario, attentionDpSize: 1 })!;
    const replicated = getCapacity(architecture, result, scenario)!;
    expect(singleGroup.weightBytesPerGpu).toBe((1e9 - attentionBytes) / 4 + attentionBytes);
    expect(singleGroup.attentionWeightBytesPerGpu).toBe(attentionBytes);
    expect(replicated.attentionWeightBytesPerGpu).toBe(attentionBytes);
    expect(replicated.weightBytesPerGpu).toBe((1e9 - attentionBytes) / 4 + attentionBytes);
  });

  test("estimates low-rank MLA queries, KV and output projections", () => {
    const architecture = {
      num_hidden_layers: 2, hidden_size: 1024, num_attention_heads: 8, q_lora_rank: 128,
      kv_lora_rank: 64, qk_nope_head_dim: 64, qk_rope_head_dim: 16, v_head_dim: 64,
    };
    expect(estimateAttentionParamsB(architecture)).toBe(
      2 * (1024 * 128 + 128 * 8 * 80 + 1024 * 80 + 64 * 8 * 128 + 1024 * 8 * 64) / 1e9,
    );
  });

  test("uses Hy4.1 Flash's wider sliding MLA projections for replicated weights", () => {
    const architecture = manualModels.find(({ name }) => name === "Tencent-Hy4.1-Flash")!
      .architecture as ModelArchitecture;
    expect(estimateAttentionParamsB(architecture)).toBe(3.150839808);
    expect(getCapacity(architecture, calculateKVCache(architecture), scenario)?.attentionWeightBytesPerGpu)
      .toBe(6301679616);
  });

  test.each([
    ["Qwen4-35B-A3B", 1.2002976, 2400595200],
    ["Ling-3.2-Air", 2.429928928, 2429928928],
  ])("counts replicated linear attention weights for %s", (name: string, paramsB: number, bytes: number) => {
    const architecture = manualModels.find((model) => model.name === name)!
      .architecture as ModelArchitecture;
    expect(estimateAttentionParamsB(architecture)).toBe(paramsB);
    expect(getCapacity(architecture, calculateKVCache(architecture), scenario)?.attentionWeightBytesPerGpu)
      .toBe(bytes);
  });

  test("counts sessions in both tiers only when the G1 weights fit and KV storage is nonzero", () => {
    const architecture = { total_params_b: 0, num_hidden_layers: 1, num_attention_heads: 1, head_dim: 512 };
    const result = calculateKVCache(architecture);
    const capacity = getCapacity(architecture, result, scenario)!;
    expect(capacity.maxSessionsG1).toBe(24576);
    expect(capacity.maxSessionsG1G2).toBe(36864);
    expect(getCapacity({ ...architecture, total_params_b: 80 }, result, scenario)?.maxSessionsG1G2).toBe(0);
    expect(getCapacity(architecture, result, { ...scenario, seqLen: 0 })?.maxSessionsG1G2).toBe(0);
  });

  test("uses native FP4 cache without reducing separately accounted index bytes", () => {
    const architecture = {
      total_params_b: 0, num_hidden_layers: 1, num_key_value_heads: 2, head_dim: 64,
      kv_dtype: "fp4", nsa_index_bytes_per_layer: 8,
    } as const;
    const result = calculateKVCache(architecture);
    expect(result.nativeKvDtype).toBe("fp4");
    expect(result.fp4).toBe(136);
    expect(result.fp8).toBe(264);
    expect(getCapacity(architecture, result, scenario)?.kvBytesPerRequestTotal).toBe(136 * scenario.seqLen);
    expect(calculateKVCache({}).nativeKvDtype).toBe("fp8");
  });

  test("floors whole sessions within each DP group rather than pooling capacity across groups", () => {
    const architecture = { total_params_b: 0, num_hidden_layers: 1, num_attention_heads: 1, head_dim: 512 };
    const result = calculateKVCache(architecture);
    const memory = { ...scenario, gpuMemoryGB: 0.75 / 1024, cpuMemoryGBPerGpu: 1 / 1024, memoryUtilization: 1 };

    const twoGroups = getCapacity(architecture, result, { ...memory, attentionDpSize: 2 })!;
    expect(twoGroups.kvBytesPerRequestPerGpu).toBe(512 * 1024);
    expect(twoGroups.maxSessionsG1).toBe(2);
    expect(twoGroups.maxSessionsG1G2).toBe(6);

    const fullDp = getCapacity(architecture, result, memory)!;
    expect(fullDp.kvBytesPerRequestPerGpu).toBe(1024 ** 2);
    expect(fullDp.maxSessionsG1).toBe(0);
    expect(fullDp.maxSessionsG1G2).toBe(4);
  });
});
