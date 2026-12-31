// Assets are vendored locally so charts and PNGs do not depend on a logo CDN.
const LABS = [
  { prefix: "DeepSeek-", lab: "DeepSeek", file: "deepseek.svg", compact: true },
  { prefix: "Mistral-", lab: "Mistral", file: "mistral.svg", compact: true },
  { prefix: "MiniMax-", lab: "MiniMax", file: "minimax.svg", compact: true },
  { prefix: "Kimi-", lab: "Moonshot AI", file: "kimi.svg", compact: true },
  { prefix: "Amazon-", lab: "Amazon", file: "amazon.svg", compact: true },
  { prefix: "Tencent-", lab: "Tencent", file: "tencent.svg", compact: true },
  { prefix: "Ling-", lab: "inclusionAI", file: "ling.svg" },
  { prefix: "Xing4.", lab: "XingChen-AGI", file: "xingchen.webp" },
  { prefix: "GLM-", lab: "Z.ai", file: "zai.svg" },
  { prefix: "ERNIE-", lab: "Baidu", file: "baidu.svg" },
  { prefix: "Inkling-", lab: "Thinking Machines Lab", file: "thinkingmachines.png" },
  { prefix: "MiMo-", lab: "Xiaomi", file: "xiaomi.svg" },
  { prefix: "Step-", lab: "StepFun", file: "stepfun.svg" },
  { prefix: "Qwen", lab: "Alibaba Qwen", file: "qwen.svg" },
  { prefix: "Muse-", lab: "Meta", file: "meta.svg" },
  { prefix: "Beam-", lab: "Reflection", file: "reflection.webp" },
  { prefix: "Nemotron-", lab: "NVIDIA", file: "nvidia.svg" },
  { prefix: "K2-Horizon-", lab: "Institute of Foundation Models", file: "ifm.webp" },
  { prefix: "Command-", lab: "Cohere", file: "cohere.svg" },
  { prefix: "MiniCPM", lab: "OpenBMB", file: "openbmb.webp" },
];

export const LAB_LOGO_URLS = LABS.map(({ file }) => `assets/labs/${file}`);

export function modelLabel(name: string): { text: string; logoUrl?: string; lab?: string } {
  const lab = LABS.find(({ prefix }) => name.startsWith(prefix));
  if (!lab) return { text: name };
  return {
    text: lab.compact ? name.slice(lab.prefix.length) : name,
    logoUrl: `assets/labs/${lab.file}`,
    lab: lab.lab,
  };
}
