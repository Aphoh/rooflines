import { expect, test } from "bun:test";
import { LAB_LOGO_URLS, modelLabel } from "./model-labels";

test("every curated model has a real, locally available lab logo", async () => {
  const models = await Bun.file("data/models.manual.json").json();
  for (const { name } of models) {
    const label = modelLabel(name);
    expect(label.lab).toBeDefined();
    expect(label.logoUrl).toBeDefined();
    expect(await Bun.file(label.logoUrl).exists()).toBe(true);
  }
  expect(new Set(LAB_LOGO_URLS).size).toBe(LAB_LOGO_URLS.length);
});

test("compact labels retain release names and unknown labs keep their full names", () => {
  expect(modelLabel("DeepSeek-V4.1-Flash-1214").text).toBe("V4.1-Flash-1214");
  expect(modelLabel("Mistral-5-Flash").text).toBe("5-Flash");
  expect(modelLabel("MiniMax-M3.1-Flash").text).toBe("M3.1-Flash");
  expect(modelLabel("NewLab-1")).toEqual({ text: "NewLab-1" });
});
