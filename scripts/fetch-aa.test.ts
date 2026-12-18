import { expect, test } from "bun:test";
import { fetchArtificialAnalysisModels } from "./aa-api";

test("fetches all Free API pages with authentication", async () => {
  const pages: string[] = [];
  const snapshot = await fetchArtificialAnalysisModels("test-key", async (url, init) => {
    expect(url.pathname).toBe("/api/v2/language/models/free");
    expect(new Headers(init.headers).get("x-api-key")).toBe("test-key");
    const page = Number(url.searchParams.get("page"));
    pages.push(String(page));
    return Response.json({
      intelligence_index_version: "5.0",
      pagination: { page, has_more: page < 3 },
      data: [{ id: String(page) }],
    });
  });

  expect(pages).toEqual(["1", "2", "3"]);
  expect(snapshot).toEqual({
    intelligence_index_version: "5.0",
    data: [{ id: "1" }, { id: "2" }, { id: "3" }],
  });
});
