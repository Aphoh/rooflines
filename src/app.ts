import { escapeHtml, formatBytes, formatMetric, formatNumber } from "./format";
import { costParetoFrontier, readableLogTicks as selectLogTicks } from "./chart-utils";
import { LAB_LOGO_URLS, modelLabel } from "./model-labels";
import Chart from "chart.js/auto";
import {
  calculateKVCache,
  getCapacity,
  getKVCacheAtSeqLen,
  getModelType,
} from "./kv";
import type {
  ArtificialAnalysisBenchmark,
  CapacityScenario,
  KvCacheResult,
  ModelsDataset,
  NormalizedModel,
} from "./types";

interface ViewModel extends NormalizedModel {
  result: KvCacheResult;
}

Chart.defaults.font.family = '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
Chart.defaults.font.size = 11;
Chart.defaults.color = "#63716c";
Chart.defaults.borderColor = "#edf0eb";
Chart.defaults.animation = false;
Chart.defaults.plugins.tooltip.backgroundColor = "#202e2b";
Chart.defaults.plugins.tooltip.padding = 12;
Chart.defaults.plugins.tooltip.cornerRadius = 6;

const CHART_VIEWS = ["footprint", "benchmark", "cost"] as const;
type ChartView = typeof CHART_VIEWS[number];
let activeView: ChartView = "footprint";
let showPointLabels = true;

const HEATMAP_SEQ_LENS = [1024, 4096, 16384, 32768, 65536, 100000, 131072];
const HEATMAP_SEQ_LABELS = ["1K", "4K", "16K", "32K", "64K", "100K", "128K"];
const BYTES_PER_TOKEN_REFERENCE_SEQ_LEN = 100000;
const HARDWARE_PRESETS = {
  B200: { numGpus: 8, gpuMemoryGB: 180, cpuMemoryGBPerGpu: 256 },
  B300: { numGpus: 8, gpuMemoryGB: 288, cpuMemoryGBPerGpu: 256 },
  GB200: { numGpus: 72, gpuMemoryGB: 192, cpuMemoryGBPerGpu: 240 },
  GB300: { numGpus: 72, gpuMemoryGB: 288, cpuMemoryGBPerGpu: 240 },
  VR200: { numGpus: 72, gpuMemoryGB: 288, cpuMemoryGBPerGpu: 384 },
} as const satisfies Record<string, Pick<CapacityScenario, "numGpus" | "gpuMemoryGB" | "cpuMemoryGBPerGpu">>;
let attentionDpOptions = [1, 2, 4, 8];

let dataset: ModelsDataset | null = null;
let viewModels: ViewModel[] = [];
let barChart: any = null;
const costCharts = new Map<string, Chart>();
let benchmarkChart: any = null;
let kvSortState = { col: HEATMAP_SEQ_LENS.length - 1, asc: true };
let batchSortState = { col: HEATMAP_SEQ_LENS.length - 1, asc: false };
let lastModelData: ViewModel[] = [];

function getEl<T extends HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing element: ${id}`);
  return element as T;
}

function getSelectValue<T extends string>(id: string): T {
  return getEl<HTMLSelectElement>(id).value as T;
}

function getNumericInput(id: string): number {
  const input = getEl<HTMLInputElement>(id);
  const value = Number(input.value);
  const min = input.min === "" ? 1 : Number(input.min);
  const max = input.max === "" ? Number.MAX_SAFE_INTEGER : Number(input.max);
  return Math.floor(Math.min(max, Math.max(min, Number.isFinite(value) ? value : min)));
}

function getScenario(seqLen?: number): CapacityScenario {
  if (!dataset) {
    throw new Error("Dataset has not loaded.");
  }

  return {
    seqLen: seqLen ?? Math.max(1, Math.floor(getNumericInput("benchmark-seq-len"))),
    gpuMemoryGB: Math.max(1, Math.floor(getNumericInput("batch-gpu-memory"))),
    cpuMemoryGBPerGpu: getNumericInput("cpu-memory"),
    numGpus: Math.max(1, Number(getEl<HTMLSelectElement>("num-gpus").value)),
    attentionDpSize: attentionDpOptions[Number(getEl<HTMLInputElement>("attention-dp-size").value)],
    memoryUtilization: dataset.defaults.memoryUtilization,
  };
}

function updateScenarioLabels(): void {
  const { gpuMemoryGB, cpuMemoryGBPerGpu, numGpus, seqLen, attentionDpSize } = getScenario();
  const dpLabel = `DP = ${attentionDpSize ?? numGpus} · TP = ${numGpus / (attentionDpSize ?? numGpus)}`;
  getEl("batch-gpu-memory-value").textContent = `${gpuMemoryGB} GB`;
  getEl("attention-dp-size-value").textContent = dpLabel;
  getEl("attention-dp-size").setAttribute("aria-valuetext", dpLabel);
  getEl("benchmark-seq-len-value").textContent = seqLen.toLocaleString();
  document.querySelectorAll<HTMLButtonElement>("[data-hardware]").forEach((button) => {
    const preset = HARDWARE_PRESETS[button.dataset.hardware as keyof typeof HARDWARE_PRESETS];
    button.setAttribute("aria-pressed", String(preset.numGpus === numGpus &&
      preset.gpuMemoryGB === gpuMemoryGB && preset.cpuMemoryGBPerGpu === cpuMemoryGBPerGpu));
  });
  document.querySelectorAll<HTMLButtonElement>("[data-gpu-memory]").forEach((button) => {
    button.setAttribute("aria-pressed", String(Number(button.dataset.gpuMemory) === gpuMemoryGB));
  });
  document.querySelectorAll<HTMLButtonElement>("[data-benchmark-seq-len]").forEach((button) => {
    button.setAttribute("aria-pressed", String(Number(button.dataset.benchmarkSeqLen) === seqLen));
  });
}

function resetAttentionDp(): void {
  const numGpus = Number(getEl<HTMLSelectElement>("num-gpus").value);
  attentionDpOptions = Array.from({ length: numGpus }, (_, index) => index + 1)
    .filter((dp) => numGpus % dp === 0);
  const slider = getEl<HTMLInputElement>("attention-dp-size");
  slider.max = String(attentionDpOptions.length - 1);
  slider.value = slider.max;
  slider.disabled = attentionDpOptions.length === 1;
}

function setHardware({ numGpus, gpuMemoryGB, cpuMemoryGBPerGpu }: (typeof HARDWARE_PRESETS)[keyof typeof HARDWARE_PRESETS] | ModelsDataset["defaults"]): void {
  getEl<HTMLSelectElement>("num-gpus").value = String(numGpus);
  getEl<HTMLInputElement>("batch-gpu-memory").value = String(gpuMemoryGB);
  getEl<HTMLInputElement>("cpu-memory").value = String(cpuMemoryGBPerGpu);
  resetAttentionDp();
}

function setGpuMemory(gb: number): void {
  getEl<HTMLInputElement>("batch-gpu-memory").value = String(gb);
  render();
}

function setBenchmarkSeqLen(seqLen: number): void {
  getEl<HTMLInputElement>("benchmark-seq-len").value = String(seqLen);
  render();
}

function bytesPerToken(model: ViewModel): number {
  return model.result[model.result.nativeKvDtype];
}

function effectiveBytesPerToken(model: ViewModel, seqLen: number, dtype: KvCacheResult["nativeKvDtype"] | "bf16" = model.result.nativeKvDtype): number {
  return getKVCacheAtSeqLen(model.result, seqLen, dtype) / seqLen;
}

function modelColor(model: ViewModel): string {
  const palette: Record<string, string> = {
    "badge-msa": "#bc6474",
    "badge-mla": "#8268ac",
    "badge-hyb": "#5383af",
    "badge-swa": "#b38036",
    "badge-mha": "#267260",
  };
  return palette[getModelType(model.result).className] ?? palette["badge-mha"];
}

function heatColor(value: number, min: number, max: number): string {
  if (value <= 0 || min <= 0 || max <= 0 || !Number.isFinite(value)) return "#f5f7f3";
  const t = min === max ? 0.5 : (Math.log(value) - Math.log(min)) / (Math.log(max) - Math.log(min));
  return `rgba(38, 114, 96, ${0.05 + Math.max(0, Math.min(1, t)) * 0.22})`;
}

function heatColorInverse(value: number, min: number, max: number): string {
  if (value <= 0) return "#f5f7f3";
  return heatColor(1 / value, 1 / max, 1 / min);
}

const labLogos = new Map<string, HTMLImageElement>();

async function loadLabLogos(): Promise<void> {
  await Promise.all(LAB_LOGO_URLS.map(async (url) => {
    const image = new Image(96, 96);
    image.src = url;
    try {
      await image.decode();
      labLogos.set(url, image);
    } catch {
      // Keep the full model name if an asset is unavailable; never invent a logo.
      console.warn(`Could not load lab logo: ${url}`);
    }
  }));
}

function pointLabel(name: string) {
  const label = modelLabel(name);
  const image = label.logoUrl ? labLogos.get(label.logoUrl) : undefined;
  return { text: image ? label.text : name, image, lab: label.lab };
}

function drawLabLogo(ctx: CanvasRenderingContext2D, image: HTMLImageElement, x: number, y: number, size: number): void {
  const scale = size / Math.max(image.naturalWidth, image.naturalHeight);
  const width = image.naturalWidth * scale;
  const height = image.naturalHeight * scale;
  ctx.drawImage(image, x + (size - width) / 2, y + (size - height) / 2, width, height);
}

function pointLabelPlugin(pluginId: string) {
  return {
    id: pluginId,
    afterDatasetsDraw(chart: any) {
      if (!showPointLabels) return;
      const { ctx, chartArea } = chart;
      const elements = chart.getDatasetMeta(0).data;
      const placed: { x: number; y: number; width: number; height: number }[] = [];
      ctx.save();
      ctx.font = "600 10px -apple-system, BlinkMacSystemFont, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      elements.forEach((element: { x: number; y: number }, index: number) => {
        const { text, image } = pointLabel(chart.data.datasets[0].data[index].name);
        const iconWidth = image ? 18 : 0;
        const width = ctx.measureText(text).width + iconWidth + 10, height = 20;
        const candidates: typeof placed = [];
        for (const radius of [18, 30, 42, 56, 72, 90, 108, 126]) {
          for (let angle = 0; angle < 8; angle += 1) {
            candidates.push({
              x: element.x + Math.cos(angle * Math.PI / 4) * radius - width / 2,
              y: element.y + Math.sin(angle * Math.PI / 4) * radius - height / 2,
              width, height,
            });
          }
        }
        const box = candidates.find((candidate) =>
          candidate.x >= chartArea.left && candidate.x + width <= chartArea.right &&
          candidate.y >= chartArea.top && candidate.y + height <= chartArea.bottom &&
          !placed.some((other) => candidate.x < other.x + other.width + 2 &&
            candidate.x + width + 2 > other.x && candidate.y < other.y + other.height + 2 &&
            candidate.y + height + 2 > other.y) &&
          !elements.some((other: { x: number; y: number }) =>
            other.x + 7 > candidate.x && other.x - 7 < candidate.x + width &&
            other.y + 7 > candidate.y && other.y - 7 < candidate.y + height),
        );
        if (!box) return;
        placed.push(box);
        ctx.beginPath();
        ctx.strokeStyle = "#aebcb3";
        ctx.lineWidth = 0.7;
        ctx.moveTo(element.x, element.y);
        ctx.lineTo(box.x + width / 2, box.y + height / 2);
        ctx.stroke();
        ctx.fillStyle = "#fff";
        ctx.fillRect(box.x, box.y, width, height);
        if (image) drawLabLogo(ctx, image, box.x + 5, box.y + 3, 14);
        ctx.fillStyle = "#394940";
        ctx.fillText(text, box.x + (width + iconWidth) / 2, box.y + height / 2);
      });
      ctx.restore();
    },
  };
}

function renderModelKey(id: string, models: ViewModel[]): void {
  getEl(id).innerHTML = models.map((model) => {
    const label = pointLabel(model.name);
    const icon = label.image ? `<img src="${escapeHtml(label.image.src)}" width="14" height="14" alt="${escapeHtml(label.lab ?? "")} logo">` : "";
    return `<li data-model-name="${escapeHtml(model.name)}"><strong style="color:${modelColor(model)}">${icon}${escapeHtml(label.text)}</strong>${
      label.text === model.name ? "" : `<span>→ ${escapeHtml(model.name)}</span>`
    }</li>`;
  }).join("");
}

function readableLogTicks(scale: any): void {
  scale.ticks = selectLogTicks(scale.ticks);
}

const compactTick = (value: string | number) =>
  new Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 1 }).format(Number(value));

function downloadChart(canvasId: string, filename: string, title: string): void {
  const canvas = getEl<HTMLCanvasElement>(canvasId);
  const titleHeight = 106;
  const keyId = canvasId === "benchmarkChart" ? "benchmark-model-key" :
    canvasId.startsWith("costChart") ? "cost-model-key" : null;
  const chart = Chart.getChart(canvas);
  const plottedNames = new Set(chart?.data.datasets[0].data.map((point: any) => point.name));
  const keyItems = keyId ? Array.from(getEl(keyId).querySelectorAll("li")).map((item) => {
    const name = item.dataset.modelName ?? item.textContent ?? "";
    return { name, image: pointLabel(name).image };
  }).filter((item) => plottedNames.has(item.name)) : [];
  const pixelRatio = canvas.width / canvas.clientWidth;
  const columns = canvas.clientWidth >= 700 ? 2 : 1;
  const rowHeight = 21 * pixelRatio;
  const keyHeight = keyItems.length ? (Math.ceil(keyItems.length / columns) + 3) * rowHeight : 0;
  const exportCanvas = document.createElement("canvas");
  exportCanvas.width = canvas.width;
  exportCanvas.height = canvas.height + titleHeight + keyHeight;
  const ctx = exportCanvas.getContext("2d");
  if (!ctx) return;

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, exportCanvas.width, exportCanvas.height);
  ctx.fillStyle = "#333333";
  const titleSize = Math.min(28, Math.max(11, canvas.width / (title.length * 0.6)));
  ctx.font = `600 ${titleSize}px -apple-system, BlinkMacSystemFont, sans-serif`;
  ctx.textAlign = "center";
  ctx.fillText(title, exportCanvas.width / 2, 40);
  ctx.font = '16px -apple-system, BlinkMacSystemFont, sans-serif';
  const scenario = getScenario();
  const caption = canvasId === "benchmarkChart" || canvasId === "costChartSessions"
    ? `${scenario.numGpus} GPUs · ${scenario.gpuMemoryGB} GB G1 + ${scenario.cpuMemoryGBPerGpu} GB G2 per GPU · DP ${scenario.attentionDpSize} · ${scenario.seqLen.toLocaleString()} context`
    : canvasId.startsWith("costChart") ? "AA Intelligence Index suite cost (USD) · smaller parameter footprint and lower cost are better"
    : `FP8 or native FP4 KV · ${BYTES_PER_TOKEN_REFERENCE_SEQ_LEN.toLocaleString()}-token reference context`;
  ctx.fillText(caption, exportCanvas.width / 2, 76, exportCanvas.width - 24);
  const previousLabels = showPointLabels;
  if (keyId && chart) {
    showPointLabels = true;
    chart.draw();
  }
  ctx.drawImage(canvas, 0, titleHeight);
  showPointLabels = previousLabels;
  if (keyId && chart) chart.draw();
  if (keyItems.length) {
    const keyTop = titleHeight + canvas.height + rowHeight;
    const columnWidth = canvas.width / columns;
    const longest = Math.max(...keyItems.map((item) => item.name.length));
    const fontSize = Math.min(12 * pixelRatio, (columnWidth - 50 * pixelRatio) / (longest * 0.6));
    ctx.textAlign = "left";
    ctx.fillStyle = "#394940";
    ctx.font = `600 ${12 * pixelRatio}px -apple-system, BlinkMacSystemFont, sans-serif`;
    ctx.fillText("Model key", 16 * pixelRatio, keyTop);
    ctx.font = `${fontSize}px -apple-system, BlinkMacSystemFont, sans-serif`;
    keyItems.forEach((item, index) => {
      const x = (index % columns) * columnWidth + 16 * pixelRatio;
      const y = keyTop + (Math.floor(index / columns) + 1) * rowHeight;
      if (item.image) drawLabLogo(ctx, item.image, x, y - 11 * pixelRatio, 14 * pixelRatio);
      ctx.fillText(item.name, x + (item.image ? 19 * pixelRatio : 0), y);
    });
  }
  ctx.fillStyle = "#999999";
  ctx.font = '12px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
  ctx.textAlign = "right";
  ctx.fillText("roofline.cc", exportCanvas.width - 10, exportCanvas.height - 10);

  const link = document.createElement("a");
  link.download = `${filename}.png`;
  link.href = exportCanvas.toDataURL("image/png");
  link.click();
}

function renderStatus(): void {
  if (!dataset) return;
  const meta = dataset.artificialAnalysis;
  const fetched = meta.fetchedAt ? new Date(meta.fetchedAt).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" }) : null;
  getEl("data-status").textContent = `${dataset.models.length} curated model configurations. ` +
    (fetched ? `Benchmark snapshot: ${fetched} · ${meta.matchedModelCount} matched models.` : "No cached benchmark snapshot in this build.");
  getEl("aa-attribution").innerHTML =
    `Benchmark data: <a href="${escapeHtml(meta.attributionUrl)}">Artificial Analysis ↗</a>. Missing scores are not estimated.`;
}

function capacityForModel(model: ViewModel, scenario: CapacityScenario) {
  if (scenario.seqLen > model.result.maxCtx) return null;
  return getCapacity(model.architecture, model.result, scenario);
}

function filteredModels(): ViewModel[] {
  const query = getEl<HTMLInputElement>("model-search").value.trim().toLocaleLowerCase();
  const architecture = getSelectValue<string>("architecture-filter");
  return viewModels.filter((model) =>
    model.name.toLocaleLowerCase().includes(query) &&
    (architecture === "all" || getModelType(model.result).label === architecture),
  );
}

function render(): void {
  if (!dataset) return;
  updateScenarioLabels();
  const modelData = filteredModels().sort((a, b) =>
    effectiveBytesPerToken(a, BYTES_PER_TOKEN_REFERENCE_SEQ_LEN) -
    effectiveBytesPerToken(b, BYTES_PER_TOKEN_REFERENCE_SEQ_LEN),
  );
  lastModelData = modelData;
  const scenario = getScenario();
  getEl("utilization-label").textContent = `${Math.round(scenario.memoryUtilization * 100)}%`;
  getEl("filter-status").textContent = `${modelData.length} of ${viewModels.length} models`;
  getEl("clear-filters").hidden = getSelectValue("architecture-filter") === "all" && !getEl<HTMLInputElement>("model-search").value;
  getEl("no-results").hidden = modelData.length > 0;
  getEl("footprint-caption").textContent = "FP8 or native FP4 KV · 100K reference context";
  for (const view of CHART_VIEWS) {
    getEl(`panel-${view}`).hidden = view !== activeView || modelData.length === 0;
  }
  if (modelData.length > 0) {
    if (activeView === "footprint") renderBarChart(modelData);
    if (activeView === "benchmark") renderBenchmarkChart(modelData);
    if (activeView === "cost") renderCostCharts(modelData);
  }
  renderKVHeatmap(modelData);
  renderBatchHeatmap(modelData);
  renderTable(modelData);
  renderStatus();
}

function setView(view: ChartView): void {
  activeView = view;
  document.querySelectorAll<HTMLButtonElement>("[data-view]").forEach((button) => {
    const selected = button.dataset.view === view;
    button.setAttribute("aria-selected", String(selected));
    button.tabIndex = selected ? 0 : -1;
  });
  render();
}

function resetScenario(): void {
  if (!dataset) return;
  const defaults = dataset.defaults;
  setHardware(defaults);
  getEl<HTMLInputElement>("benchmark-seq-len").value = String(defaults.seqLen);
}

function renderBarChart(modelData: ViewModel[]): void {
  const ctx = getEl<HTMLCanvasElement>("barChart").getContext("2d");
  if (!ctx) return;
  if (barChart) barChart.destroy();

  const logScale = getEl<HTMLInputElement>("log-scale").checked;
  getEl<HTMLCanvasElement>("barChart").parentElement!.style.height = `${Math.max(340, modelData.length * 28 + 65)}px`;
  barChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: modelData.map((model) => model.name),
      datasets: [
        {
          data: modelData.map((model) =>
            effectiveBytesPerToken(model, BYTES_PER_TOKEN_REFERENCE_SEQ_LEN),
          ),
          backgroundColor: modelData.map(modelColor),
          borderRadius: 3,
          barThickness: 12,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      indexAxis: "y",
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            title: (items: any[]) => items[0]?.label || "",
            label: (context: any) => {
              const model = modelData[context.dataIndex];
              const type = getModelType(model.result).label;
              return [
                `${formatNumber(context.raw)} effective bytes/token at ${BYTES_PER_TOKEN_REFERENCE_SEQ_LEN.toLocaleString()} tokens (${type})`,
                `Raw append cost: ${formatNumber(bytesPerToken(model))} bytes/token (${model.result.nativeKvDtype.toUpperCase()})`,
              ];
            },
          },
        },
      },
      scales: {
        x: {
          type: logScale ? "logarithmic" : "linear",
          min: logScale ? undefined : 0,
          position: "top",
          title: { display: true, text: `Bytes / token · ${logScale ? "logarithmic" : "linear"} scale` },
          ticks: { maxTicksLimit: 5, minRotation: 0, maxRotation: 0, autoSkipPadding: 20, callback: compactTick },
          border: { display: false },
        },
        y: {
          ticks: {
            font: { size: 10 }, autoSkip: false,
            callback: function(this: any, value: string | number) {
              const label = this.getLabelForValue(Number(value));
              const limit = this.chart.width < 500 ? 22 : 48;
              return label.length > limit ? `${label.slice(0, limit - 1)}…` : label;
            },
          },
          grid: { display: false }, border: { display: false },
        },
      },
    },
  });
}

const usd = (value: number) => new Intl.NumberFormat("en-US", {
  style: "currency", currency: "USD", minimumFractionDigits: 2, maximumFractionDigits: 2,
}).format(value);

function renderCostCharts(modelData: ViewModel[]): void {
  const scenario = getScenario();
  const modelsWithCost = modelData.filter((model) => {
    const cost = model.artificialAnalysis?.totalSuiteCostUsd;
    return cost !== undefined && Number.isFinite(cost) && cost >= 0;
  });
  const missingCount = modelData.length - modelsWithCost.length;
  getEl("cost-status").textContent = `${modelsWithCost.length} of ${modelData.length} filtered models have suite cost data.` +
    (missingCount ? ` ${missingCount} without cost data omitted; costs are not estimated.` : "");

  const plots = [
    { id: "Sessions", label: "Max sessions stored in G1/G2", direction: "max" as const },
    { id: "Active", label: "Active parameters (B)", direction: "min" as const },
    { id: "Total", label: "Total parameters (B)", direction: "min" as const },
  ];
  const plottedModels = new Set<ViewModel>();
  for (const plot of plots) {
    const canvasId = `costChart${plot.id}`;
    costCharts.get(canvasId)?.destroy();
    costCharts.delete(canvasId);
    const points = modelsWithCost.flatMap((model) => {
      const capacity = plot.id === "Sessions" ? capacityForModel(model, scenario) : null;
      const x = plot.id === "Sessions" ? capacity?.maxSessionsG1G2 :
        plot.id === "Active" ? model.architecture.active_params_b : model.architecture.total_params_b;
      if (x === undefined || !Number.isFinite(x) || x <= 0) return [];
      plottedModels.add(model);
      return [{ x, y: model.artificialAnalysis!.totalSuiteCostUsd!, name: model.name, model, capacity }];
    });
    const frontier = costParetoFrontier(points, plot.direction);
    const frontierPoints = new Set(frontier);
    const empty = points.length === 0;
    getEl(`${canvasId}-wrap`).hidden = empty;
    getEl(`${canvasId}-empty`).hidden = !empty;
    getEl(`${canvasId}-empty`).textContent = modelsWithCost.length === 0
      ? "No suite cost data is available for these models. Try clearing your filters."
      : plot.id === "Sessions" ? "No model with suite cost data fits this scenario. Try more GPUs, more memory, or a shorter context."
      : "No parameter counts are available for these models.";
    getEl(`${canvasId}-status`).textContent = `${points.length} plotted · ${frontier.length} on the Pareto frontier` +
      (plot.id === "Sessions" ? ` · ${scenario.seqLen.toLocaleString()} tokens · ${scenario.numGpus} GPUs · ${scenario.gpuMemoryGB} GB G1 + ${scenario.cpuMemoryGBPerGpu} GB G2 per GPU · attention DP ${scenario.attentionDpSize}.` : ".");
    document.querySelector<HTMLButtonElement>(`[data-download-canvas="${canvasId}"]`)!.disabled = empty;
    if (empty) continue;
    const ctx = getEl<HTMLCanvasElement>(canvasId).getContext("2d");
    if (!ctx) continue;
    costCharts.set(canvasId, new Chart(ctx, {
      type: "scatter",
      data: {
        datasets: [
          {
            label: "Models", data: points,
            backgroundColor: points.map((point) => modelColor(point.model)),
            pointRadius: points.map((point) => frontierPoints.has(point) ? 7 : 5),
            pointHoverRadius: 9, pointHitRadius: 12,
            pointBorderColor: points.map((point) => frontierPoints.has(point) ? "#202e2b" : "#fff"),
            pointBorderWidth: 1.5,
          },
          {
            label: "Pareto frontier", data: frontier, showLine: true, fill: false,
            borderColor: "#267260", borderDash: [6, 4], borderWidth: 2,
            pointRadius: 0, pointHitRadius: 0, pointHoverRadius: 0,
          },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        layout: { padding: { top: 16, right: 16 } },
        plugins: {
          legend: { display: false },
          tooltip: {
            mode: "nearest", axis: "xy", intersect: true,
            // Dense mobile clusters (or exact ties) must not create a tooltip taller than the canvas.
            filter: (item, index, items) => item.datasetIndex === 0 &&
              index === items.findIndex((candidate) => candidate.datasetIndex === 0),
            callbacks: {
              label: (context: any) => {
                const point = context.raw;
                return [
                  point.name,
                  `AA suite cost: ${usd(point.y)}`,
                  `${plot.label}: ${point.x.toLocaleString()}`,
                  ...(point.capacity ? [`G1 alone: ${point.capacity.maxSessionsG1.toLocaleString()} sessions`] : []),
                  `Intelligence Index: ${formatMetric(point.model.artificialAnalysis?.intelligenceIndex)}`,
                  frontierPoints.has(point) ? "Pareto frontier" : "Dominated in this comparison",
                ];
              },
            },
          },
        },
        scales: {
          x: {
            type: "logarithmic", title: { display: true, text: plot.label },
            afterBuildTicks: readableLogTicks,
            ticks: { maxTicksLimit: 5, minRotation: 0, maxRotation: 0, autoSkipPadding: 20, callback: compactTick },
          },
          y: {
            beginAtZero: true, title: { display: true, text: "Total suite cost (USD) ↓" },
            ticks: { maxTicksLimit: 6, callback: (value) => `$${compactTick(value)}` },
          },
        },
      },
      plugins: [pointLabelPlugin(`${canvasId}-labels`)],
    }));
  }
  renderModelKey("cost-model-key", [...plottedModels]);
}

function renderBenchmarkChart(modelData: ViewModel[]): void {
  const ctx = getEl<HTMLCanvasElement>("benchmarkChart").getContext("2d");
  if (!ctx) return;
  if (benchmarkChart) benchmarkChart.destroy();

  const scenario = getScenario();
  const rows = modelData
    .map((model) => ({
      model,
      aa: model.artificialAnalysis,
      capacity: capacityForModel(model, scenario),
    }))
    .filter(
      (row): row is {
        model: ViewModel;
        aa: ArtificialAnalysisBenchmark;
        capacity: NonNullable<ReturnType<typeof getCapacity>>;
      } =>
        row.aa !== null &&
        row.aa.intelligenceIndex !== undefined &&
        row.capacity !== null &&
        row.capacity.maxSessionsG1G2 > 0,
    );

  renderModelKey("benchmark-model-key", rows.map((row) => row.model));
  const empty = rows.length === 0;
  getEl("benchmark-chart-wrap").hidden = empty;
  getEl("benchmark-empty").hidden = !empty;
  document.querySelector<HTMLButtonElement>('[data-download-canvas="benchmarkChart"]')!.disabled = empty;
  if (empty) {
    getEl("benchmark-status").textContent = "";
    const hasScores = modelData.some((model) => model.artificialAnalysis?.intelligenceIndex !== undefined);
    getEl("benchmark-empty").textContent = hasScores
      ? "No scored model fits this scenario. Try more GPUs, more memory, or a shorter context."
      : "No intelligence scores are available for these models in this benchmark snapshot. Try clearing your filters.";
    return;
  }

  getEl("benchmark-status").textContent =
    `Showing ${rows.length} models at ${scenario.seqLen.toLocaleString()} tokens, ${scenario.numGpus} GPUs with ${scenario.gpuMemoryGB} GB G1 + ${scenario.cpuMemoryGBPerGpu} GB G2 per GPU, attention DP ${scenario.attentionDpSize}.`;

  benchmarkChart = new Chart(ctx, {
    type: "scatter",
    data: {
      datasets: [
        {
          data: rows.map((row) => ({
            x: row.capacity.maxSessionsG1G2,
            y: row.aa.intelligenceIndex,
            name: row.model.name,
            row,
          })),
          backgroundColor: rows.map((row) => modelColor(row.model)),
          pointRadius: 6,
          pointHoverRadius: 9,
          pointBorderColor: '#fff',
          pointBorderWidth: 1.5,
          pointHitRadius: 12,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      layout: { padding: { top: 16, right: 16 } },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (context: any) => {
              const row = context.raw.row;
              return [
                `${row.model.name}: ${context.raw.y} intelligence`,
                `G1+G2 sessions: ${row.capacity.maxSessionsG1G2.toLocaleString()}`,
                `G1 (HBM) alone: ${row.capacity.maxSessionsG1.toLocaleString()} · G2 (CPU) adds ${(row.capacity.maxSessionsG1G2 - row.capacity.maxSessionsG1).toLocaleString()}`,
                `KV/session/GPU: ${formatBytes(row.capacity.kvBytesPerRequestPerGpu)} (${row.model.result.nativeKvDtype.toUpperCase()})`,
                `Weights/GPU: ${formatBytes(row.capacity.weightBytesPerGpu)} (${formatBytes(row.capacity.attentionWeightBytesPerGpu)} attention)`,
                `Speed: ${formatMetric(row.aa.meanOutputTokensPerSecond && row.aa.meanOutputTokensPerSecond > 0 ? row.aa.meanOutputTokensPerSecond : undefined, " tok/s")}`,
                `Price: ${formatMetric(row.aa.priceBlendedUsdPer1MTokens, " USD/1M")}`,
              ];
            },
          },
        },
      },
      scales: {
        x: {
          type: "logarithmic",
          title: { display: true, text: "Max Sessions Stored in G1/G2" },
          afterBuildTicks: readableLogTicks,
          ticks: { maxTicksLimit: 5, minRotation: 0, maxRotation: 0, autoSkipPadding: 20, callback: compactTick },
        },
        y: {
          title: { display: true, text: "Artificial Analysis Intelligence Index" },
        },
      },
    },
    plugins: [pointLabelPlugin("benchmark-labels")],
  });
}

function renderKVHeatmap(modelData: ViewModel[]): void {
  const sortSeqLen = HEATMAP_SEQ_LENS[kvSortState.col];
  const sorted = [...modelData].sort((a, b) => {
    const aValue = getKVCacheAtSeqLen(a.result, sortSeqLen, a.result.nativeKvDtype);
    const bValue = getKVCacheAtSeqLen(b.result, sortSeqLen, b.result.nativeKvDtype);
    return kvSortState.asc ? aValue - bValue : bValue - aValue;
  });

  const colRanges = HEATMAP_SEQ_LENS.map((seqLen) => {
    const values = sorted
      .map((model) => getKVCacheAtSeqLen(model.result, seqLen, model.result.nativeKvDtype))
      .filter((value) => value > 0);
    return { min: Math.min(...values), max: Math.max(...values) };
  });

  let html = '<table class="heatmap"><thead><tr><th>Model</th><th>Type</th>';
  HEATMAP_SEQ_LABELS.forEach((label, index) => {
    const arrow = index === kvSortState.col ? (kvSortState.asc ? " ↑" : " ↓") : "";
    html += `<th scope="col"><button type="button" class="heatmap-sort" data-kv-sort-col="${index}" aria-label="Sort by ${label}">${label}<span class="sort-arrow">${arrow}</span></button></th>`;
  });
  html += "</tr></thead><tbody>";

  sorted.forEach((model) => {
    const type = getModelType(model.result);
    html += `<tr><td>${escapeHtml(model.name)}</td><td><span class="badge ${type.className}">${type.label}</span></td>`;
    HEATMAP_SEQ_LENS.forEach((seqLen, colIndex) => {
      const value = getKVCacheAtSeqLen(model.result, seqLen, model.result.nativeKvDtype);
      const bg = heatColor(value, colRanges[colIndex].min, colRanges[colIndex].max);
      html += `<td style="background:${bg}">${formatBytes(value)}</td>`;
    });
    html += "</tr>";
  });

  html += "</tbody></table>";
  getEl("kvHeatmap").innerHTML = html;
}

function kvSortCol(colIdx: number): void {
  if (kvSortState.col === colIdx) kvSortState.asc = !kvSortState.asc;
  else {
    kvSortState.col = colIdx;
    kvSortState.asc = true;
  }
  renderKVHeatmap(lastModelData);
}

function renderBatchHeatmap(modelData: ViewModel[]): void {
  const scenario = getScenario();
  const modelsWithParams = modelData.filter(
    (model) => model.architecture.total_params_b !== undefined || model.architecture.checkpoint_weight_bytes !== undefined,
  );

  const getMaxSessions = (model: ViewModel, seqLen: number) =>
    capacityForModel(model, { ...scenario, seqLen })?.maxSessionsG1G2 ?? 0;

  const sortSeqLen = HEATMAP_SEQ_LENS[batchSortState.col];
  const sorted = [...modelsWithParams].sort((a, b) => {
    const aValue = getMaxSessions(a, sortSeqLen);
    const bValue = getMaxSessions(b, sortSeqLen);
    return batchSortState.asc ? aValue - bValue : bValue - aValue;
  });

  const colRanges = HEATMAP_SEQ_LENS.map((seqLen) => {
    const values = sorted.map((model) => getMaxSessions(model, seqLen)).filter((value) => value > 0);
    return { min: values.length ? Math.min(...values) : 1, max: values.length ? Math.max(...values) : 1 };
  });

  let html = '<table class="heatmap"><thead><tr><th>Model</th>';
  HEATMAP_SEQ_LABELS.forEach((label, index) => {
    const arrow = index === batchSortState.col ? (batchSortState.asc ? " ↑" : " ↓") : "";
    html += `<th scope="col"><button type="button" class="heatmap-sort" data-batch-sort-col="${index}" aria-label="Sort by ${label}">${label}<span class="sort-arrow">${arrow}</span></button></th>`;
  });
  html += "</tr></thead><tbody>";

  sorted.forEach((model) => {
    html += `<tr><td>${escapeHtml(model.name)}</td>`;
    HEATMAP_SEQ_LENS.forEach((seqLen, colIndex) => {
      const sessions = getMaxSessions(model, seqLen);
      const bg = sessions === 0 ? "#f5f7f3" : heatColorInverse(sessions, colRanges[colIndex].min, colRanges[colIndex].max);
      const text = sessions === 0 ? "-" : sessions.toLocaleString();
      html += `<td style="background:${bg}">${text}</td>`;
    });
    html += "</tr>";
  });

  html += "</tbody></table>";
  getEl("batchHeatmap").innerHTML = html;
}

function batchSortCol(colIdx: number): void {
  if (batchSortState.col === colIdx) batchSortState.asc = !batchSortState.asc;
  else {
    batchSortState.col = colIdx;
    batchSortState.asc = false;
  }
  renderBatchHeatmap(lastModelData);
}

function renderTable(modelData: ViewModel[]): void {
  const tbody = getEl<HTMLTableSectionElement>("model-tbody");
  const contextLength = 131072;

  tbody.innerHTML = modelData
    .map((model) => {
      const result = model.result;
      const type = getModelType(result);
      const bf16PerTokenAt100k = effectiveBytesPerToken(model, BYTES_PER_TOKEN_REFERENCE_SEQ_LEN, "bf16");
      const nativePerTokenAt100k = effectiveBytesPerToken(model, BYTES_PER_TOKEN_REFERENCE_SEQ_LEN);
      const bf16At128k = getKVCacheAtSeqLen(result, contextLength, "bf16");
      const nativeAt128k = getKVCacheAtSeqLen(result, contextLength, result.nativeKvDtype);

      let layersInfo: string | number = result.numLayers;
      if (result.deepseekV4) {
        layersInfo = `${result.deepseekV4.c4Layers}C4+${result.deepseekV4.c128Layers}C128`;
        if (result.deepseekV4.swaOnlyLayers > 0) layersInfo += `+${result.deepseekV4.swaOnlyLayers}S`;
      } else if (result.miniMaxM3) {
        layersInfo = `${result.miniMaxM3.denseLayers}D+${result.miniMaxM3.sparseLayers}S`;
      } else if (result.hasHybridLinear) {
        layersInfo = `${result.numFullLayers}F+${result.numLinearLayers}L`;
        if (result.numNoAttentionLayers > 0) layersInfo += `+${result.numNoAttentionLayers}MLP`;
      } else if (result.hasHybrid) layersInfo = `${result.numFullLayers}F+${result.numSlidingLayers}S`;

      const bounded = result.slidingWindow && contextLength > result.slidingWindow;
      const fixedNote =
        result.fixedPerRequest > 0
          ? ` <span class="muted">+${formatBytes(result.fixedPerRequest)}/req</span>`
          : "";
      const aa = model.artificialAnalysis;

      const headDimInfo =
        result.vHeadDim !== result.headDim ? `${result.headDim}+${result.vHeadDim}v` : result.headDim;

      return `<tr>
        <td><strong>${escapeHtml(model.name)}</strong>${fixedNote}</td>
        <td><span class="badge ${type.className}">${type.label}</span></td>
        <td>${layersInfo}</td>
        <td>${result.useMLA ? "-" : result.kvHeads}</td>
        <td>${headDimInfo}</td>
        <td>${formatNumber(bf16PerTokenAt100k)}</td>
        <td>${formatNumber(nativePerTokenAt100k)} <span class="muted">${result.nativeKvDtype.toUpperCase()}</span></td>
        <td>${formatBytes(bf16At128k)}${bounded ? "*" : ""}</td>
        <td>${formatBytes(nativeAt128k)}${bounded ? "*" : ""}</td>
        <td>${formatMetric(aa?.intelligenceIndex)}</td>
        <td>${formatMetric(aa?.meanOutputTokensPerSecond && aa.meanOutputTokensPerSecond > 0 ? aa.meanOutputTokensPerSecond : undefined)}</td>
        <td>${formatMetric(aa?.meanTimeToFirstTokenSeconds)}</td>
        <td>${formatMetric(aa?.priceBlendedUsdPer1MTokens)}</td>
        <td>${formatMetric(model.architecture.active_params_b)}</td>
        <td>${formatMetric(model.architecture.total_params_b)}</td>
        <td>${aa?.totalSuiteCostUsd === undefined ? "—" : usd(aa.totalSuiteCostUsd)}</td>
      </tr>`;
    })
    .join("");
}

function bindClickHandlers(): void {
  document.addEventListener("click", (event) => {
    if (!(event.target instanceof Element)) return;
    const button = event.target.closest<HTMLButtonElement>("button");
    if (!button) return;

    if (button.dataset.view) {
      setView(button.dataset.view as ChartView);
      return;
    }
    if (button.id === "reset-scenario") {
      resetScenario();
      render();
      return;
    }
    if (button.id === "clear-filters") {
      getEl<HTMLInputElement>("model-search").value = "";
      getEl<HTMLSelectElement>("architecture-filter").value = "all";
      render();
      return;
    }
    const benchmarkSeqLen = button.dataset.benchmarkSeqLen;
    if (benchmarkSeqLen) {
      setBenchmarkSeqLen(Number(benchmarkSeqLen));
      return;
    }

    const hardware = button.dataset.hardware as keyof typeof HARDWARE_PRESETS | undefined;
    if (hardware) {
      setHardware(HARDWARE_PRESETS[hardware]);
      render();
      return;
    }

    const gpuMemory = button.dataset.gpuMemory;
    if (gpuMemory) {
      setGpuMemory(Number(gpuMemory));
      return;
    }

    const kvSortColumn = button.dataset.kvSortCol;
    if (kvSortColumn) {
      kvSortCol(Number(kvSortColumn));
      return;
    }

    const batchSortColumn = button.dataset.batchSortCol;
    if (batchSortColumn) {
      batchSortCol(Number(batchSortColumn));
      return;
    }

    const canvasId = button.dataset.downloadCanvas;
    const filename = button.dataset.downloadFilename;
    const title = button.dataset.downloadTitle;
    if (canvasId && filename && title) downloadChart(canvasId, filename, title);
  });
}

async function loadDataset(): Promise<ModelsDataset> {
  const response = await fetch("data/models.json", { cache: "no-cache" });
  if (!response.ok) {
    throw new Error(`Failed to load data/models.json: ${response.status}`);
  }
  return (await response.json()) as ModelsDataset;
}

async function main(): Promise<void> {
  try {
    bindClickHandlers();
    dataset = await loadDataset();
    await loadLabLogos();
    resetScenario();
    viewModels = dataset.models.map((model) => ({
      ...model,
      result: calculateKVCache(model.architecture),
    }));
    const architectures = [...new Set(viewModels.map((model) => getModelType(model.result).label))].sort();
    getEl("architecture-filter").innerHTML += architectures
      .map((label) => `<option value="${escapeHtml(label)}">${escapeHtml(label)}</option>`).join("");
    getEl("num-gpus").addEventListener("change", () => {
      resetAttentionDp();
      render();
    });
    for (const id of ["architecture-filter", "log-scale"]) {
      getEl(id).addEventListener("change", render);
    }
    for (const id of ["batch-gpu-memory", "cpu-memory", "attention-dp-size", "benchmark-seq-len", "model-search"]) {
      getEl(id).addEventListener("input", render);
    }
    for (const id of ["benchmark-seq-len", "cpu-memory"]) {
      getEl(id).addEventListener("change", () => {
        getEl<HTMLInputElement>(id).value = String(getNumericInput(id));
        render();
      });
    }
    document.querySelectorAll<HTMLInputElement>(".point-label-toggle").forEach((input) => {
      input.addEventListener("change", () => {
        showPointLabels = input.checked;
        document.querySelectorAll<HTMLInputElement>(".point-label-toggle").forEach((toggle) => {
          toggle.checked = showPointLabels;
        });
        render();
      });
    });
    getEl("tab-footprint").parentElement!.addEventListener("keydown", (event) => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
      event.preventDefault();
      const views = CHART_VIEWS;
      const index = views.indexOf(activeView);
      const next = event.key === "Home" ? 0 : event.key === "End" ? views.length - 1 :
        (index + (event.key === "ArrowRight" ? 1 : -1) + views.length) % views.length;
      setView(views[next]);
      getEl(`tab-${views[next]}`).focus();
    });
    render();
  } catch (error) {
    console.error(error);
    getEl("data-status").textContent = "Model data could not be loaded. Please refresh the page or try again later.";
    getEl("filter-status").textContent = "Data unavailable";
    getEl("no-results").hidden = false;
    getEl("no-results").textContent = "We couldn’t load the model configurations. Please refresh to try again.";
    for (const view of CHART_VIEWS) getEl(`panel-${view}`).hidden = true;
  }
}

void main();
