export const AA_MODELS_URL = "https://artificialanalysis.ai/api/v2/language/models/free";

export async function fetchArtificialAnalysisModels(
  apiKey: string,
  request: (url: URL, init: RequestInit) => Promise<Response> = fetch,
) {
  const data: unknown[] = [];
  let intelligenceIndexVersion: unknown;
  for (let page = 1; ; page += 1) {
    const url = new URL(AA_MODELS_URL);
    url.searchParams.set("page", String(page));

    const response = await request(url, { headers: { "x-api-key": apiKey } });
    if (!response.ok) {
      throw new Error(`Artificial Analysis request failed on page ${page}: ${response.status} ${response.statusText}`);
    }

    const body = await response.json();
    if (!Array.isArray(body?.data) || body.pagination?.page !== page ||
        typeof body.pagination.has_more !== "boolean") {
      throw new Error(`Artificial Analysis returned an invalid response on page ${page}.`);
    }

    if (page === 1) intelligenceIndexVersion = body.intelligence_index_version ?? null;
    data.push(...body.data);
    if (!body.pagination.has_more) return { intelligence_index_version: intelligenceIndexVersion, data };
  }
}
