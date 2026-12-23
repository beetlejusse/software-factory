/**
 * The Gemini upstream. Gemini CLI is pointed at `<proxy>/gemini` through
 * `GOOGLE_GEMINI_BASE_URL` and holds only a run token, so the proxy has to recognise a provider
 * that names its model in the path rather than the body and authenticates with `x-goog-api-key`.
 */
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  createModelProxy,
  extractUsage,
  harnessEnv,
  type RunGrant,
  type RunningProxy,
  RunRegistry,
  SseUsageTracker,
  serveProxy,
  type UsageRecord,
  upstreamsFromEnv,
} from "../src/index.ts";
import { type FakeUpstream, startFakeUpstream } from "./fake-upstream.ts";

// Fake values only. Nothing here is a real credential.
const REAL_GEMINI_KEY = "test-key-gemini-REAL-0003";
const MODEL = "gemini-2.5-flash";

let upstream: FakeUpstream;
let proxy: RunningProxy;
let registry: RunRegistry;
let clock = 1_000_000;
let records: UsageRecord[];

function grant(over: Partial<RunGrant> = {}): RunGrant {
  return {
    runId: "run-1",
    providers: ["gemini"],
    models: [`gemini/${MODEL}`],
    budget: { maxTokens: 100_000 },
    expiresAt: clock + 60_000,
    ...over,
  };
}

beforeEach(async () => {
  clock = 1_000_000;
  const mine: UsageRecord[] = [];
  records = mine;
  upstream = await startFakeUpstream();
  registry = new RunRegistry({ now: () => clock });
  const handler = createModelProxy({
    upstreams: { gemini: { baseUrl: upstream.url, apiKey: REAL_GEMINI_KEY } },
    registry,
    onUsage: (r) => mine.push(r),
    now: () => clock,
  });
  proxy = await serveProxy(handler, { port: 0 });
});

afterEach(async () => {
  await proxy.close();
  await upstream.close();
});

function generate(token: string, model = MODEL, action = "generateContent", body = {}) {
  return fetch(`${proxy.url}/gemini/v1beta/models/${model}:${action}`, {
    method: "POST",
    headers: { "x-goog-api-key": token, "content-type": "application/json" },
    body: JSON.stringify({ contents: [{ role: "user", parts: [{ text: "hi" }] }], ...body }),
  });
}

describe("gemini routing and credential swap", () => {
  it("forwards generateContent and sends the real key, never the run token", async () => {
    const token = await registry.issue(grant());
    const res = await generate(token);
    expect(res.status).toBe(200);
    expect(upstream.requests).toHaveLength(1);
    const seen = upstream.requests[0];
    expect(seen?.url).toBe(`/v1beta/models/${MODEL}:generateContent`);
    expect(seen?.headers["x-goog-api-key"]).toBe(REAL_GEMINI_KEY);
    // The placeholder the harness carries must not reach the upstream in any form.
    expect(JSON.stringify(seen?.headers)).not.toContain(token);
    expect(seen?.headers.authorization).toBeUndefined();
  });

  it("reads the key the Gemini CLI sends, and also accepts a bearer token", async () => {
    const token = await registry.issue(grant());
    const bearer = await fetch(`${proxy.url}/gemini/v1beta/models/${MODEL}:generateContent`, {
      method: "POST",
      headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
      body: JSON.stringify({ contents: [] }),
    });
    expect(bearer.status).toBe(200);
  });

  it("refuses a missing or unknown run token", async () => {
    const noToken = await fetch(`${proxy.url}/gemini/v1beta/models/${MODEL}:generateContent`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: "{}",
    });
    expect(noToken.status).toBe(401);
    expect((await generate("sfrun_not-a-real-token")).status).toBe(401);
    expect(upstream.requests).toHaveLength(0);
  });

  it("allows token counting under a budget too small for generation", async () => {
    const token = await registry.issue(grant({ budget: { maxTokens: 1 } }));
    expect((await generate(token, "other-model", "countTokens")).status).toBe(403);
    expect((await generate(token, MODEL, "countTokens")).status).toBe(200);
    expect((await generate(token)).status).toBe(402);
    expect(upstream.requests).toHaveLength(1);
  });

  it("requires inline input and a single output candidate before dispatch", async () => {
    const token = await registry.issue(grant());
    for (const action of ["generateContent", "streamGenerateContent", "countTokens"]) {
      for (const body of [
        { cachedContent: "cachedContents/test" },
        { generate_content_request: { cached_content: "cachedContents/test" } },
        { contents: [{ parts: [{ fileData: { fileUri: "files/test" } }] }] },
        { tools: [{ fileSearch: { fileSearchStoreNames: ["fileSearchStores/test"] } }] },
        { generationConfig: { candidateCount: 2 } },
        { generation_config: { candidate_count: 2 } },
        { generationConfig: { maxOutputTokens: 2, max_output_tokens: 20 } },
        // A nested file reference under either spelling of the function response, including a
        // part that carries both so neither spelling can hide one the other check skipped.
        {
          contents: [
            { parts: [{ function_response: { parts: [{ file_data: { fileUri: "files/t" } }] } }] },
          ],
        },
        {
          contents: [
            {
              parts: [
                {
                  functionResponse: { parts: [] },
                  function_response: { parts: [{ fileData: { fileUri: "files/t" } }] },
                },
              ],
            },
          ],
        },
      ])
        expect((await generate(token, MODEL, action, body)).status).toBe(400);
    }
    expect(
      (await generate(token, MODEL, "generateContent?generationConfig.candidateCount=2")).status,
    ).toBe(400);
    expect(upstream.requests).toHaveLength(0);
    expect(
      (
        await generate(token, MODEL, "generateContent", {
          tools: [{ functionDeclarations: [{ name: "readFile" }] }],
          generationConfig: { candidateCount: 1 },
        })
      ).status,
    ).toBe(200);
  });

  it("allows only the documented paths", async () => {
    const token = await registry.issue(grant());
    expect((await generate(token, MODEL, "streamGenerateContent")).status).toBe(200);
    expect((await generate(token, MODEL, "countTokens")).status).toBe(200);
    const listed = await fetch(`${proxy.url}/gemini/v1beta/models`, {
      headers: { "x-goog-api-key": token },
    });
    expect(listed.status).toBe(200);
    // Everything else on the upstream stays unreachable.
    for (const path of [
      "/v1beta/files",
      "/v1beta/cachedContents",
      "/v1beta/models/x:embedContent",
    ]) {
      const res = await fetch(`${proxy.url}/gemini${path}`, {
        method: "POST",
        headers: { "x-goog-api-key": token, "content-type": "application/json" },
        body: "{}",
      });
      expect(res.status, path).toBe(403);
    }
  });

  it("refuses a run whose grant does not carry the gemini provider", async () => {
    const token = await registry.issue(grant({ providers: ["anthropic"] }));
    const res = await generate(token);
    expect(res.status).toBe(403);
    expect(records.at(-1)?.outcome).toBe("refused_provider");
  });

  it("answers 503 when no gemini upstream is configured", async () => {
    const token = await registry.issue(grant());
    const handle = createModelProxy({ registry, upstreams: {} });
    const res = await handle(
      new Request(`${proxy.url}/gemini/v1beta/models/${MODEL}:generateContent`, {
        method: "POST",
        headers: { "x-goog-api-key": token },
        body: JSON.stringify({ contents: [] }),
      }),
    );
    expect(res.status).toBe(503);
  });
});

describe("the model a gemini request names in its path", () => {
  it("is checked against the grant, not taken from the body", async () => {
    const token = await registry.issue(grant());
    // The path names a model the grant does not allow; a compliant body cannot rescue it.
    const res = await generate(token, "gemini-2.5-pro", "generateContent", { model: MODEL });
    expect(res.status).toBe(403);
    expect(records.at(-1)?.outcome).toBe("refused_model");
    expect(records.at(-1)?.model).toBe("gemini-2.5-pro");
    expect(upstream.requests).toHaveLength(0);
  });

  it("is recorded on the usage line for an allowed model", async () => {
    const token = await registry.issue(grant());
    await generate(token);
    expect(records.at(-1)?.model).toBe(MODEL);
    expect(records.at(-1)?.provider).toBe("gemini");
  });

  it("matches a wildcard grant", async () => {
    const token = await registry.issue(grant({ models: ["gemini/*"] }));
    expect((await generate(token, "gemini-3-pro")).status).toBe(200);
  });
});

describe("gemini usage accounting", () => {
  it("keeps the cached prompt out of the input it bills twice", () => {
    // promptTokenCount is documented to already include cachedContentTokenCount.
    const usage = extractUsage("gemini", {
      usageMetadata: {
        promptTokenCount: 1000,
        cachedContentTokenCount: 400,
        candidatesTokenCount: 50,
        thoughtsTokenCount: 20,
        toolUsePromptTokenCount: 7,
        totalTokenCount: 1077,
      },
    });
    expect(usage).toEqual({
      inputTokens: 607, // 1000 - 400 cached, + 7 tool-use prompt
      outputTokens: 70, // 50 candidates + 20 thoughts
      cacheTokens: 400,
      cacheReadTokens: 400,
    });
    // input + output + cache reconciles with the vendor's own total.
    expect(607 + 70 + 400).toBe(1077);
  });

  it("reports nothing when the body carries no usageMetadata", () => {
    expect(extractUsage("gemini", { candidates: [] })).toBeUndefined();
    expect(extractUsage("gemini", {})).toBeUndefined();
    // An Anthropic-shaped usage object must not be read as a Gemini one.
    expect(extractUsage("gemini", { usage: { input_tokens: 5 } })).toBeUndefined();
  });

  it("never lets a cached count larger than the prompt drive the input negative", () => {
    const usage = extractUsage("gemini", {
      usageMetadata: { promptTokenCount: 10, cachedContentTokenCount: 99, candidatesTokenCount: 1 },
    });
    expect(usage?.inputTokens).toBe(0);
    expect(usage?.cacheTokens).toBe(10);
  });

  it("reserves only the output the request's generationConfig asked for", async () => {
    // 10_000 of budget is under the 16_384 default, so this can only pass if the nested cap is read.
    const token = await registry.issue(grant({ budget: { maxTokens: 10_000 } }));
    const small = await generate(token, MODEL, "generateContent", {
      generationConfig: { maxOutputTokens: 64 },
    });
    expect(small.status).toBe(200);
    // The snake_case spelling the REST API also accepts.
    const snake = await generate(token, MODEL, "generateContent", {
      generation_config: { max_output_tokens: 64 },
    });
    expect(snake.status).toBe(200);
    // With no cap at all the default worst case applies and the budget refuses it.
    const unbounded = await generate(token);
    expect(unbounded.status).toBe(402);
  });

  it("charges what the upstream reported for a non-streamed answer", async () => {
    const token = await registry.issue(grant());
    upstream.respond((_req, res) => {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          candidates: [{ finishReason: "STOP" }],
          usageMetadata: { promptTokenCount: 30, candidatesTokenCount: 12 },
        }),
      );
    });
    await generate(token);
    const last = records.at(-1);
    expect(last?.usage).toMatchObject({ inputTokens: 30, outputTokens: 12 });
    expect(last?.usageBasis).toBe("reported");
  });
});

describe("a streamed gemini response", () => {
  const chunk = (data: unknown) => `data: ${JSON.stringify(data)}\n\n`;

  it("settles on the chunk that carries a finish reason", () => {
    const t = new SseUsageTracker("gemini");
    t.push(new TextEncoder().encode(chunk({ usageMetadata: { promptTokenCount: 40 } })));
    expect(t.final).toBe(false);
    expect(t.usage.inputTokens).toBe(40);
    t.push(
      new TextEncoder().encode(
        chunk({
          candidates: [{ finishReason: "STOP" }],
          usageMetadata: { promptTokenCount: 40, candidatesTokenCount: 9 },
        }),
      ),
    );
    expect(t.final).toBe(true);
    expect(t.usage).toMatchObject({ inputTokens: 40, outputTokens: 9 });
  });

  it("stays unsettled while the stream is only paused at a token limit", () => {
    const t = new SseUsageTracker("gemini");
    t.push(
      new TextEncoder().encode(
        chunk({
          candidates: [{ finishReason: "CONTINUATION" }],
          usageMetadata: { promptTokenCount: 40, candidatesTokenCount: 9 },
        }),
      ),
    );
    // CONTINUATION means the response is not yet complete, so this is no closing report.
    expect(t.final).toBe(false);
  });

  it("charged from the reservation keeps its cached prompt at the cache-read rate", async () => {
    const token = await registry.issue(grant());
    upstream.respond((_req, res) => {
      res.writeHead(200, { "content-type": "text/event-stream" });
      // No chunk carries a finish reason, so the request is settled from its reservation.
      res.end(
        chunk({
          usageMetadata: {
            promptTokenCount: 1000,
            cachedContentTokenCount: 800,
            candidatesTokenCount: 3,
          },
        }),
      );
    });
    const res = await generate(token, MODEL, "streamGenerateContent", {
      generationConfig: { maxOutputTokens: 64 },
    });
    await res.text();
    expect(records.at(-1)).toMatchObject({
      usageBasis: "reserved",
      usage: { inputTokens: 200, outputTokens: 64, cacheTokens: 800, cacheReadTokens: 800 },
    });
  });

  it("charged from the reservation bills no ordinary input for a wholly cached prompt", async () => {
    const token = await registry.issue(grant());
    upstream.respond((_req, res) => {
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.end(
        chunk({
          usageMetadata: {
            promptTokenCount: 1000,
            cachedContentTokenCount: 1000,
            candidatesTokenCount: 3,
          },
        }),
      );
    });
    const res = await generate(token, MODEL, "streamGenerateContent", {
      generationConfig: { maxOutputTokens: 64 },
    });
    await res.text();
    expect(records.at(-1)).toMatchObject({
      usageBasis: "reserved",
      usage: { inputTokens: 0, outputTokens: 64, cacheTokens: 1000, cacheReadTokens: 1000 },
    });
  });

  it("stays unsettled when no chunk ever reports a finish reason", () => {
    const t = new SseUsageTracker("gemini");
    t.push(new TextEncoder().encode(chunk({ usageMetadata: { promptTokenCount: 5 } })));
    t.push(new TextEncoder().encode(chunk({ usageMetadata: { promptTokenCount: 5 } })));
    expect(t.final).toBe(false);
    expect(t.usage.inputTokens).toBe(5);
  });
});

describe("gemini configuration", () => {
  it("is read from GEMINI_API_KEY with an overridable upstream", () => {
    expect(upstreamsFromEnv({ GEMINI_API_KEY: "test-key-gemini-0004" }).gemini).toEqual({
      apiKey: "test-key-gemini-0004",
      baseUrl: "https://generativelanguage.googleapis.com",
    });
    expect(
      upstreamsFromEnv({
        GEMINI_API_KEY: "test-key-gemini-0005",
        GEMINI_UPSTREAM_URL: "http://127.0.0.1:11434",
      }).gemini?.baseUrl,
    ).toBe("http://127.0.0.1:11434");
    expect(upstreamsFromEnv({}).gemini).toBeUndefined();
  });

  it("points Gemini CLI at the proxy's gemini route with the run token", () => {
    const env = harnessEnv("http://127.0.0.1:55610", "sfrun_x");
    expect(env.gemini).toEqual({
      GOOGLE_GEMINI_BASE_URL: "http://127.0.0.1:55610/gemini",
      GEMINI_API_KEY: "sfrun_x",
    });
  });
});
