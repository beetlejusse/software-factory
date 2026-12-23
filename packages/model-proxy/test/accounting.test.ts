import { describe, expect, it } from "vitest";
import {
  createModelProxy,
  type RegistryOptions,
  type RunGrant,
  RunRegistry,
  SseUsageTracker,
  type UsageRecord,
} from "../src/index.ts";

// Fake values only. Nothing here is a real credential.
const UPSTREAM = { baseUrl: "https://provider.test", apiKey: "test-key-provider-0001" };

function grant(over: Partial<RunGrant> = {}): RunGrant {
  return {
    runId: "run-1",
    providers: ["anthropic", "openai"],
    models: ["test-model"],
    budget: { maxTokens: 1000 },
    expiresAt: 10_000,
    ...over,
  };
}

interface Harness {
  registry: RunRegistry;
  records: UsageRecord[];
  /** How many requests reached the provider. */
  dispatched: () => number;
  setClock: (ms: number) => void;
  handler: (req: Request) => Promise<Response>;
}

function harness(
  respond: () => Response | Promise<Response>,
  registryOptions?: RegistryOptions,
): Harness {
  let clock = 1;
  let dispatched = 0;
  const records: UsageRecord[] = [];
  const registry = new RunRegistry({ now: () => clock, ...registryOptions });
  const handler = createModelProxy({
    registry,
    upstreams: { anthropic: UPSTREAM, openai: UPSTREAM },
    now: () => clock,
    onUsage: (record) => records.push(record),
    fetch: (async (_url: string | URL | Request, _init?: RequestInit) => {
      dispatched += 1;
      return respond();
    }) as typeof fetch,
  });
  return {
    registry,
    records,
    dispatched: () => dispatched,
    setClock: (ms) => {
      clock = ms;
    },
    handler,
  };
}

/** A chat completion request. Its body is 55 bytes: an input estimate of 19 tokens. */
function chat(
  token: string,
  body: Record<string, unknown> = {},
  path = "/openai/v1/chat/completions",
) {
  return new Request(`https://proxy.test${path}`, {
    method: "POST",
    headers: { authorization: `Bearer ${token}` },
    body: JSON.stringify({ model: "test-model", max_tokens: 50, messages: [], ...body }),
  });
}

const EST_INPUT = Math.ceil(
  JSON.stringify({ model: "test-model", max_tokens: 50, messages: [] }).length / 3,
);

function sseResponse(events: string[]): Response {
  return new Response(events.join(""), { headers: { "content-type": "text/event-stream" } });
}

function data(value: unknown): string {
  return `data: ${JSON.stringify(value)}\n\n`;
}

describe("a successful answer with no usage is charged the reserved worst case", () => {
  it("for a plain response, and says so in the usage log", async () => {
    const h = harness(() => Response.json({ choices: [{ message: { content: "Hello!" } }] }));
    const token = await h.registry.issue(grant());
    const res = await h.handler(chat(token));
    expect(res.status).toBe(200);
    // Passed through untouched: the charge is the proxy's business, not the client's.
    expect(await res.json()).toEqual({ choices: [{ message: { content: "Hello!" } }] });
    expect(h.registry.summary("run-1")?.tokens).toBe(EST_INPUT + 50);
    expect(h.records.at(-1)).toMatchObject({
      outcome: "ok",
      status: 200,
      usageBasis: "reserved",
      usage: { inputTokens: EST_INPUT, outputTokens: 50, cacheTokens: 0 },
    });
  });

  it("so a provider that never reports usage cannot be used to spend without limit", async () => {
    const h = harness(() => Response.json({ choices: [] }));
    const token = await h.registry.issue(grant({ budget: { maxTokens: 3 * (EST_INPUT + 50) } }));
    const statuses: number[] = [];
    for (let call = 0; call < 6; call++) statuses.push((await h.handler(chat(token))).status);
    expect(statuses).toEqual([200, 200, 200, 402, 402, 402]);
    expect(h.dispatched()).toBe(3);
    expect(h.registry.summary("run-1")?.tokens).toBe(3 * (EST_INPUT + 50));
  });

  it("for an empty usage object, a body that is not JSON, and no body at all", async () => {
    const bodies: (() => Response)[] = [
      () => Response.json({ usage: {} }),
      () => Response.json({ usage: { prompt_tokens: 0, completion_tokens: 0 } }),
      () => Response.json({ usage: null }),
      () => new Response("<html>ok</html>", { headers: { "content-type": "text/html" } }),
      () => new Response(null, { status: 204 }),
    ];
    for (const body of bodies) {
      const h = harness(body);
      const token = await h.registry.issue(grant());
      await h.handler(chat(token));
      expect(h.registry.summary("run-1")?.tokens).toBe(EST_INPUT + 50);
      expect(h.records.at(-1)?.usageBasis).toBe("reserved");
    }
  });

  it("in dollars too, at the reservation's price", async () => {
    const h = harness(() => Response.json({ id: "no-usage" }), {
      prices: { "test-model": { inputUsdPerMTok: 1_000_000, outputUsdPerMTok: 2_000_000 } },
    });
    const token = await h.registry.issue(grant({ budget: { maxTokens: 1000, maxUsd: 1000 } }));
    await h.handler(chat(token));
    expect(h.registry.summary("run-1")?.usd).toBe(EST_INPUT + 2 * 50);
  });

  it("for a stream that ends without ever reporting usage", async () => {
    // OpenAI chat completions stream no usage unless the client asked for it.
    const h = harness(() =>
      sseResponse([
        data({ choices: [{ delta: { content: "a" } }] }),
        data({ choices: [{ delta: { content: "b" } }] }),
        "data: [DONE]\n\n",
      ]),
    );
    const token = await h.registry.issue(grant());
    const res = await h.handler(chat(token, { stream: true }));
    await res.text();
    expect(h.registry.summary("run-1")?.tokens).toBe(
      Math.ceil(
        JSON.stringify({ model: "test-model", max_tokens: 50, messages: [], stream: true }).length /
          3,
      ) + 50,
    );
    expect(h.records.at(-1)).toMatchObject({ streamed: true, usageBasis: "reserved" });
  });

  it("for the output of a stream that stops before its closing usage report", async () => {
    // Anthropic: message_start gives the input and a placeholder for output.
    const h = harness(() =>
      sseResponse([
        `event: message_start\n${data({ type: "message_start", message: { usage: { input_tokens: 7, output_tokens: 1 } } })}`,
        `event: content_block_delta\n${data({ type: "content_block_delta", delta: { text: "all of the answer" } })}`,
      ]),
    );
    const token = await h.registry.issue(grant());
    const res = await h.handler(chat(token, { stream: true }, "/anthropic/v1/messages"));
    await res.text();
    // The reported input is kept; the output is unknown, so the request's maximum is charged.
    expect(h.records.at(-1)).toMatchObject({
      usageBasis: "reserved",
      usage: { inputTokens: 7, outputTokens: 50, cacheTokens: 0 },
    });
    expect(h.registry.summary("run-1")?.tokens).toBe(57);
  });

  describe("with the cache counts the stream reported, each at its own rate", () => {
    // $1 per token for input, cache writes cost 1.25x as much and cache reads a tenth.
    const prices = {
      "test-model": {
        inputPerMTok: 1_000_000,
        outputPerMTok: 2_000_000,
        cacheReadPerMTok: 100_000,
        cacheWritePerMTok: 1_250_000,
      },
    };
    const cutOff = (cache: Record<string, number>, inputTokens = 7) =>
      harness(
        () =>
          sseResponse([
            `event: message_start\n${data({ type: "message_start", message: { usage: { input_tokens: inputTokens, output_tokens: 1, ...cache } } })}`,
            `event: content_block_delta\n${data({ type: "content_block_delta", delta: { text: "part of the answer" } })}`,
          ]),
        { prices },
      );
    const budget = { maxTokens: 10_000, maxUsd: 10_000 };

    it("so cache reads aren't billed as input", async () => {
      const h = cutOff({ cache_read_input_tokens: 1000, cache_creation_input_tokens: 0 });
      const token = await h.registry.issue(grant({ budget }));
      const res = await h.handler(chat(token, { stream: true }, "/anthropic/v1/messages"));
      await res.text();
      expect(h.records.at(-1)).toMatchObject({
        usageBasis: "reserved",
        usage: { inputTokens: 7, outputTokens: 50, cacheTokens: 1000, cacheReadTokens: 1000 },
      });
      expect(h.registry.summary("run-1")?.usd).toBeCloseTo(7 + 2 * 50 + 1000 * 0.1);
    });

    it("so cache writes are never charged less than the provider bills", async () => {
      const h = cutOff({ cache_read_input_tokens: 0, cache_creation_input_tokens: 1000 });
      const token = await h.registry.issue(grant({ budget }));
      const res = await h.handler(chat(token, { stream: true }, "/anthropic/v1/messages"));
      await res.text();
      expect(h.records.at(-1)).toMatchObject({
        usageBasis: "reserved",
        usage: { inputTokens: 7, outputTokens: 50, cacheTokens: 1000, cacheWriteTokens: 1000 },
      });
      expect(h.registry.summary("run-1")?.usd).toBeCloseTo(7 + 2 * 50 + 1000 * 1.25);
    });

    it("so a prompt served wholly from cache isn't also charged its estimated input", async () => {
      const h = cutOff({ cache_read_input_tokens: 1000, cache_creation_input_tokens: 0 }, 0);
      const token = await h.registry.issue(grant({ budget }));
      const res = await h.handler(chat(token, { stream: true }, "/anthropic/v1/messages"));
      await res.text();
      expect(h.records.at(-1)).toMatchObject({
        usageBasis: "reserved",
        usage: { inputTokens: 0, outputTokens: 50, cacheTokens: 1000, cacheReadTokens: 1000 },
      });
      expect(h.registry.summary("run-1")?.usd).toBeCloseTo(2 * 50 + 1000 * 0.1);
    });
  });

  it("when the client hangs up on a stream before the closing usage report", async () => {
    let cancelled = false;
    const h = harness(() => {
      const encoder = new TextEncoder();
      const body = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(
            encoder.encode(
              `event: message_start\n${data({ type: "message_start", message: { usage: { input_tokens: 9, output_tokens: 1 } } })}`,
            ),
          );
          // Never closes on its own.
        },
        cancel() {
          cancelled = true;
        },
      });
      return new Response(body, { headers: { "content-type": "text/event-stream" } });
    });
    const token = await h.registry.issue(grant());
    const res = await h.handler(chat(token, { stream: true }, "/anthropic/v1/messages"));
    const reader = (res.body as ReadableStream<Uint8Array>).getReader();
    await reader.read();
    await reader.cancel();
    expect(h.records.at(-1)).toMatchObject({
      outcome: "client_closed",
      usageBasis: "reserved",
      usage: { inputTokens: 9, outputTokens: 50 },
    });
    expect(cancelled || h.registry.summary("run-1")?.tokens === 59).toBe(true);
  });

  it("settles the reservation instead of leaking it when a non-SSE response body errors mid-read", async () => {
    const h = harness(
      () =>
        new Response(
          new ReadableStream<Uint8Array>({
            start(controller) {
              controller.enqueue(new TextEncoder().encode('{"partial":'));
              controller.error(new Error("upstream reset mid-body"));
            },
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        ),
    );
    const token = await h.registry.issue(grant({ budget: { maxTokens: 2 * (EST_INPUT + 50) } }));
    const res = await h.handler(chat(token));
    expect(res.status).toBe(502);
    expect(h.records.at(-1)).toMatchObject({
      outcome: "upstream_error",
      status: 200,
      streamed: false,
      usageBasis: "reserved",
      usage: { inputTokens: EST_INPUT, outputTokens: 50, cacheTokens: 0 },
    });
    expect(h.registry.summary("run-1")?.tokens).toBe(EST_INPUT + 50);
    // Reservation was settled rather than leaked, so a second request fits in the remaining budget.
    expect(h.registry.reserve("run-1", "test-model", EST_INPUT, 50, "openai").ok).toBe(true);
  });

  it("releases the reservation at zero when a non-SSE 5xx response body errors mid-read", async () => {
    const h = harness(
      () =>
        new Response(
          new ReadableStream<Uint8Array>({
            start(controller) {
              controller.error(new Error("upstream 500 truncated"));
            },
          }),
          { status: 500, headers: { "content-type": "application/json" } },
        ),
    );
    const token = await h.registry.issue(grant({ budget: { maxTokens: EST_INPUT + 50 } }));
    const res = await h.handler(chat(token));
    expect(res.status).toBe(502);
    expect(h.records.at(-1)).toMatchObject({
      outcome: "upstream_error",
      status: 500,
      usageBasis: "reported",
      usage: { inputTokens: 0, outputTokens: 0, cacheTokens: 0 },
    });
    expect(h.registry.summary("run-1")?.tokens).toBe(0);
    expect(h.registry.reserve("run-1", "test-model", EST_INPUT, 50, "openai").ok).toBe(true);
  });
});

describe("what is still charged as reported", () => {
  it("a final usage report, also when it is larger than the reservation", async () => {
    const h = harness(() =>
      Response.json({ usage: { prompt_tokens: 400, completion_tokens: 90 } }),
    );
    const token = await h.registry.issue(grant());
    await h.handler(chat(token));
    expect(h.records.at(-1)).toMatchObject({
      usageBasis: "reported",
      usage: { inputTokens: 400, outputTokens: 90 },
    });
    expect(h.registry.summary("run-1")?.tokens).toBe(490);
  });

  it("a stream whose closing report arrived", async () => {
    const h = harness(() =>
      sseResponse([
        `event: message_start\n${data({ type: "message_start", message: { usage: { input_tokens: 12, output_tokens: 1 } } })}`,
        `event: message_delta\n${data({ type: "message_delta", usage: { output_tokens: 7 } })}`,
        `event: message_stop\n${data({ type: "message_stop" })}`,
      ]),
    );
    const token = await h.registry.issue(grant());
    await (await h.handler(chat(token, { stream: true }, "/anthropic/v1/messages"))).text();
    expect(h.records.at(-1)).toMatchObject({
      usageBasis: "reported",
      usage: { inputTokens: 12, outputTokens: 7 },
    });
  });

  it("nothing, for a provider error or a path the provider does not bill", async () => {
    const failing = harness(() =>
      Response.json({ error: { type: "overloaded_error" } }, { status: 529 }),
    );
    const failingToken = await failing.registry.issue(grant());
    expect((await failing.handler(chat(failingToken))).status).toBe(529);
    expect(failing.registry.summary("run-1")?.tokens).toBe(0);
    expect(failing.records.at(-1)?.usageBasis).toBe("reported");

    const counting = harness(() => Response.json({ input_tokens: 31 }));
    const countingToken = await counting.registry.issue(grant());
    const res = await counting.handler(
      chat(countingToken, {}, "/anthropic/v1/messages/count_tokens"),
    );
    expect(res.status).toBe(200);
    expect(counting.registry.summary("run-1")?.tokens).toBe(0);
  });

  it("the tracker knows a placeholder from a closing report", () => {
    const encode = (text: string) => new TextEncoder().encode(text);
    const anthropic = new SseUsageTracker("anthropic");
    anthropic.push(
      encode(
        data({ type: "message_start", message: { usage: { input_tokens: 3, output_tokens: 1 } } }),
      ),
    );
    expect(anthropic.final).toBe(false);
    anthropic.push(encode(data({ type: "message_delta", usage: { output_tokens: 9 } })));
    expect(anthropic.final).toBe(true);

    const openai = new SseUsageTracker("openai");
    openai.push(encode(data({ type: "response.created", response: { usage: null } })));
    openai.push(encode(data({ choices: [{ delta: { content: "a" } }], usage: null })));
    expect(openai.final).toBe(false);
    openai.push(
      encode(
        data({
          type: "response.completed",
          response: { usage: { input_tokens: 5, output_tokens: 6 } },
        }),
      ),
    );
    expect(openai.final).toBe(true);
  });
});

describe("a run that dies while its request body is arriving", () => {
  /** A request whose body arrives only when the test lets it. */
  function slowRequest(token: string) {
    const body = Promise.withResolvers<void>();
    const stream = new ReadableStream<Uint8Array>({
      async start(controller) {
        await body.promise;
        controller.enqueue(
          new TextEncoder().encode(
            JSON.stringify({ model: "test-model", max_tokens: 50, messages: [] }),
          ),
        );
        controller.close();
      },
    });
    const request = new Request("https://proxy.test/openai/v1/chat/completions", {
      method: "POST",
      headers: { authorization: `Bearer ${token}` },
      body: stream,
      duplex: "half",
    } as RequestInit);
    return { request, sendBody: () => body.resolve() };
  }

  it("is refused when it was revoked in the meantime, and nothing is sent", async () => {
    const h = harness(() => Response.json({ usage: { prompt_tokens: 1, completion_tokens: 1 } }));
    const token = await h.registry.issue(grant());
    const { request, sendBody } = slowRequest(token);
    const pending = h.handler(request);
    // Let the proxy accept the token and start waiting for the body.
    await new Promise((resolve) => setTimeout(resolve, 10));
    h.registry.revoke("run-1");
    sendBody();
    const res = await pending;
    expect(res.status).toBe(401);
    expect(h.dispatched()).toBe(0);
    expect(h.records.at(-1)).toMatchObject({ outcome: "refused_auth", runId: "run-1" });
    expect(h.registry.summary("run-1")).toMatchObject({ requests: 0, tokens: 0 });
  });

  it("is refused when it expired in the meantime, and nothing is sent", async () => {
    const h = harness(() => Response.json({ usage: { prompt_tokens: 1, completion_tokens: 1 } }));
    const token = await h.registry.issue(grant({ expiresAt: 500 }));
    const { request, sendBody } = slowRequest(token);
    const pending = h.handler(request);
    await new Promise((resolve) => setTimeout(resolve, 10));
    h.setClock(500);
    sendBody();
    expect((await pending).status).toBe(401);
    expect(h.dispatched()).toBe(0);
  });

  it("goes through when the run is still alive", async () => {
    const h = harness(() => Response.json({ usage: { prompt_tokens: 1, completion_tokens: 1 } }));
    const token = await h.registry.issue(grant());
    const { request, sendBody } = slowRequest(token);
    const pending = h.handler(request);
    await new Promise((resolve) => setTimeout(resolve, 10));
    sendBody();
    expect((await pending).status).toBe(200);
    expect(h.dispatched()).toBe(1);
  });
});

describe("one credential per run", () => {
  it("holds when the coordinator's issue calls race, and the survivor can be revoked", async () => {
    const registry = new RunRegistry({ now: () => 1 });
    const results = await Promise.allSettled(
      Array.from({ length: 8 }, () => registry.issue(grant())),
    );
    const issued = results.filter((entry) => entry.status === "fulfilled");
    expect(issued).toHaveLength(1);
    const token = (issued[0] as PromiseFulfilledResult<string>).value;
    expect((await registry.lookup(token)).ok).toBe(true);
    registry.revoke("run-1");
    expect(await registry.lookup(token)).toMatchObject({ ok: false, reason: "revoked" });
    expect(registry.reserve("run-1", "test-model", 1, 1)).toMatchObject({
      ok: false,
      code: "revoked",
    });
  });

  it("a revoke that lands while the token is being issued still kills it", async () => {
    const registry = new RunRegistry({ now: () => 1 });
    const issuing = registry.issue(grant());
    expect(registry.revoke("run-1")).toBe(true);
    const token = await issuing;
    expect(await registry.lookup(token)).toMatchObject({ ok: false, reason: "revoked" });
  });

  it("defaults a missing per-run token cap and respects an explicit zero", async () => {
    const registry = new RunRegistry({ now: () => 1 });
    await registry.issue({ ...grant(), budget: {} });
    expect(registry.maxTokens("run-1")).toBe(50_000_000);
    expect(registry.reserve("run-1", "test-model", 50_000_000, 1)).toMatchObject({
      code: "budget",
    });
    await registry.issue(grant({ runId: "zero", budget: { maxTokens: 0 } }));
    expect(registry.reserve("zero", "test-model", 0, 1)).toMatchObject({ code: "budget" });
  });

  it("says why a reservation was refused", async () => {
    const registry = new RunRegistry({ now: () => 1 });
    await registry.issue(grant({ budget: { maxTokens: 10 }, expiresAt: 1 }));
    expect(registry.reserve("nobody", "test-model", 1, 1)).toMatchObject({ code: "unknown_run" });
    expect(registry.reserve("run-1", "test-model", 1, 1)).toMatchObject({ code: "expired" });
    await registry.issue(grant({ runId: "run-2", budget: { maxTokens: 10 } }));
    expect(registry.reserve("run-2", "test-model", 6, 6)).toMatchObject({ code: "budget" });
    expect(registry.reserve("run-2", "test-model", 4, 6)).toMatchObject({
      ok: true,
      reservation: { tokens: 10, estInputTokens: 4, maxOutputTokens: 6 },
    });
  });
});
