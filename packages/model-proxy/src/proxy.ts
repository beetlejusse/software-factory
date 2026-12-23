import { usageCostUsd } from "./prices.ts";
import { modelMatches, type Reservation, type RunRegistry } from "./registry.ts";
import type { Outcome, Provider, Usage, UsageBasis, UsageRecord } from "./types.ts";
import { extractUsage, SseUsageTracker, totalTokens, ZERO_USAGE } from "./usage.ts";

type WebBody = NonNullable<ConstructorParameters<typeof Response>[0]>;

export interface Upstream {
  /** For example `https://api.anthropic.com` or `http://127.0.0.1:11434/v1`. */
  baseUrl: string;
  /** The real key. It lives only in the proxy's memory. */
  apiKey: string;
}

export interface ProxyOptions {
  upstreams: Partial<Record<Provider, Upstream>>;
  registry: RunRegistry;
  /** Called once per request, answered or refused. */
  onUsage?: (record: UsageRecord) => void;
  fetch?: typeof fetch;
  now?: () => number;
  /** Largest request body accepted. Default 32 MiB. */
  maxBodyBytes?: number;
  /** Used to reserve budget when a request does not say how much output it wants. */
  defaultMaxOutputTokens?: number;
  /** Rough size of a token in request bytes, used to reserve input budget. Default 3. */
  bytesPerToken?: number;
  /**
   * Whether a lease token's lease is still live (ADR-0018): asked on every request a lease token
   * makes, after its lookup, from the coordinator's lease table. False refuses the request as an
   * expired token would be (401). A token's own revocation and expiry are checked again,
   * synchronously, just before the request is sent.
   */
  live?: (lease: { runId: string; leaseId: string }) => boolean | Promise<boolean>;
  /**
   * Whether a token's run must wait to spend: asked after its lookup (and `live`), before anything
   * is read or set aside. A reason refuses the request with a 503, which clients retry; undefined
   * lets it on. Asked with no run for a token the registry doesn't know, where a reason is what
   * the caller is told instead of a 401. `factory up --serve-workers` holds a run it restored after
   * a restart here until its account has been checked against its recorded spend (P2-R2d N2), and
   * every lease token while its spend ledger is damaged (N1). The registry refuses a held run's
   * reservation too (`holdRun`), synchronously, just before the request is sent.
   */
  held?: (runId: string | undefined) => string | undefined | Promise<string | undefined>;
}

interface Route {
  method: "GET" | "POST";
  pattern: RegExp;
  needsModel: boolean;
  /** The provider charges for a successful answer on this path. */
  billable: boolean;
  /**
   * Gemini names the model in the path rather than the body, so `pattern`'s first capture group
   * holds it. The other providers carry it in the body's `model`.
   */
  modelInPath?: boolean;
}

/** Only these upstream paths are reachable. Everything else (files, admin, batches) is refused. */
const ROUTES: Record<Provider, Route[]> = {
  anthropic: [
    { method: "POST", pattern: /^\/v1\/messages$/, needsModel: true, billable: true },
    {
      method: "POST",
      pattern: /^\/v1\/messages\/count_tokens$/,
      needsModel: true,
      billable: false,
    },
    {
      method: "GET",
      pattern: /^\/v1\/models(\/[A-Za-z0-9._-]+)?$/,
      needsModel: false,
      billable: false,
    },
  ],
  openai: [
    { method: "POST", pattern: /^\/v1\/responses$/, needsModel: true, billable: true },
    { method: "POST", pattern: /^\/v1\/chat\/completions$/, needsModel: true, billable: true },
    {
      method: "GET",
      pattern: /^\/v1\/models(\/[A-Za-z0-9._:-]+)?$/,
      needsModel: false,
      billable: false,
    },
  ],
  gemini: [
    {
      method: "POST",
      pattern: /^\/v1beta\/models\/([A-Za-z0-9][A-Za-z0-9._-]*):generateContent$/,
      needsModel: true,
      billable: true,
      modelInPath: true,
    },
    {
      method: "POST",
      pattern: /^\/v1beta\/models\/([A-Za-z0-9][A-Za-z0-9._-]*):streamGenerateContent$/,
      needsModel: true,
      billable: true,
      modelInPath: true,
    },
    {
      method: "POST",
      pattern: /^\/v1beta\/models\/([A-Za-z0-9][A-Za-z0-9._-]*):countTokens$/,
      needsModel: true,
      billable: false,
      modelInPath: true,
    },
    {
      method: "GET",
      pattern: /^\/v1beta\/models(\/[A-Za-z0-9._-]+)?$/,
      needsModel: false,
      billable: false,
    },
  ],
};

const SAFE_PATH = /^\/[A-Za-z0-9._~\-/:]*$/;

const STRIP_REQUEST_HEADERS = new Set([
  "host",
  "connection",
  "keep-alive",
  "proxy-authorization",
  "proxy-connection",
  "te",
  "trailer",
  "transfer-encoding",
  "upgrade",
  "content-length",
  "authorization",
  "x-api-key",
  "x-goog-api-key",
  "cookie",
  "accept-encoding",
  "forwarded",
  "x-forwarded-for",
  "x-forwarded-host",
  "x-forwarded-proto",
]);

const STRIP_RESPONSE_HEADERS = new Set([
  "connection",
  "keep-alive",
  "transfer-encoding",
  "content-encoding",
  "content-length",
  "set-cookie",
  "trailer",
  "upgrade",
]);

function jsonError(status: number, type: string, message: string): Response {
  return new Response(JSON.stringify({ type: "error", error: { type, message } }), {
    status,
    headers: { "content-type": "application/json" },
  });
}

/**
 * Anthropic clients send `x-api-key`; OpenAI clients send a bearer token; Gemini CLI and the
 * `@google/genai` SDK send `x-goog-api-key`. Each provider prefers its own, and accepts the
 * others. The key is never taken from the query string, so a run token cannot end up in a URL.
 */
function clientToken(headers: Headers, provider: Provider): string | undefined {
  const key = headers.get("x-api-key") ?? undefined;
  const goog = headers.get("x-goog-api-key") ?? undefined;
  const auth = headers.get("authorization");
  const bearer = auth ? /^Bearer\s+(\S+)$/i.exec(auth)?.[1] : undefined;
  if (provider === "anthropic") return key ?? goog ?? bearer;
  if (provider === "gemini") return goog ?? bearer ?? key;
  return bearer ?? goog ?? key;
}

async function readBounded(req: Request, max: number): Promise<Uint8Array | "too_large"> {
  const declared = Number(req.headers.get("content-length"));
  if (Number.isFinite(declared) && declared > max) return "too_large";
  if (!req.body) return new Uint8Array(0);
  const reader = req.body.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > max) {
      await reader.cancel();
      return "too_large";
    }
    chunks.push(value);
  }
  const out = new Uint8Array(size);
  let at = 0;
  for (const c of chunks) {
    out.set(c, at);
    at += c.byteLength;
  }
  return out;
}

function positiveInt(v: unknown): number | undefined {
  return typeof v === "number" && Number.isFinite(v) && v > 0 ? Math.ceil(v) : undefined;
}

function object(value: unknown): Record<string, unknown> | undefined {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : undefined;
}

// Examine the provider's resource-bearing fields, leaving arbitrary function arguments,
// tool results and user-defined JSON schemas alone.
function geminiRequestError(body: Record<string, unknown>, url: URL): string | undefined {
  for (const [name, value] of url.searchParams) {
    if (name !== "alt" || (value !== "sse" && value !== "json"))
      return "unsupported Gemini query parameter";
  }
  for (const request of [
    body,
    object(body.generateContentRequest),
    object(body.generate_content_request),
  ]) {
    if (!request) continue;
    if ("cachedContent" in request || "cached_content" in request)
      return "cached content is not available to this run";
    // Only client-executed function tools keep their inputs inside this request.
    if (
      Array.isArray(request.tools) &&
      request.tools.some((tool) =>
        Object.keys(object(tool) ?? {}).some(
          (name) => name !== "functionDeclarations" && name !== "function_declarations",
        ),
      )
    )
      return "provider-executed Gemini tools are not supported";
    if ("generationConfig" in request && "generation_config" in request)
      return "specify generation config only once";
    for (const config of [object(request.generationConfig), object(request.generation_config)]) {
      if (!config) continue;
      if ("maxOutputTokens" in config && "max_output_tokens" in config)
        return "specify the output limit only once";
      for (const key of ["maxOutputTokens", "max_output_tokens"]) {
        if (
          key in config &&
          !(typeof config[key] === "number" && Number.isSafeInteger(config[key]) && config[key] > 0)
        )
          return "the output limit must be a positive integer";
      }
      for (const key of ["candidateCount", "candidate_count"]) {
        if (key in config && config[key] !== 1)
          return "only single-candidate generation is supported";
      }
    }
    const contents = Array.isArray(request.contents) ? request.contents : [request.contents];
    for (const content of [...contents, request.systemInstruction, request.system_instruction]) {
      const parts = object(content)?.parts;
      if (!Array.isArray(parts)) continue;
      for (const part of parts) {
        const p = object(part);
        if (!p) continue;
        // Both spellings reach Gemini, so a part carrying each one would hide a file reference
        // behind whichever this check skipped. Rejected together, as the other keys here are.
        if ("functionResponse" in p && "function_response" in p)
          return "specify the function response only once";
        const nested = object(p.functionResponse)?.parts ?? object(p.function_response)?.parts;
        if (
          [p, ...(Array.isArray(nested) ? nested : [])].some((v) => {
            const item = object(v);
            return item && ("fileData" in item || "file_data" in item);
          })
        )
          return "referenced files are not available to this run";
      }
    }
  }
}

function requestedOutput(
  provider: Provider,
  body: Record<string, unknown>,
  fallback: number,
): number {
  if (provider === "gemini") {
    const config = object(body.generationConfig ?? body.generation_config);
    return positiveInt(config?.maxOutputTokens ?? config?.max_output_tokens) ?? fallback;
  }
  for (const key of ["max_tokens", "max_completion_tokens", "max_output_tokens"]) {
    const v = positiveInt(body[key]);
    if (v !== undefined) return v;
  }
  return fallback;
}

/**
 * Decides what a finished request is charged.
 *
 * The rule for missing usage is: **charge the reserved worst case.** By the time a response
 * arrives the provider has done the work and will bill for it, so refusing the response would
 * not unspend anything; charging zero would let a run spend without limit. So a successful
 * answer on a billable path is charged what the provider reported only if that report is its
 * final one. Otherwise each part the provider did not settle is charged from the reservation:
 * the estimated input if no input count was seen (a zero input reported beside cache tokens is
 * a count: the whole prompt was cached), and for output the larger of what was
 * reported so far and the most the request allowed. This covers a body with no `usage`, a
 * stream that never reports usage, and a stream cut off (by either side) before its closing
 * report. Cache tokens are charged as reported, with their read and write split, so each is
 * priced at its own rate: they are counted with the input (Anthropic's `message_start`,
 * Gemini's `usageMetadata`) and don't grow afterwards.
 *
 * A failed request (no answer, or a 4xx/5xx) and a path the provider does not charge for
 * settle at what was reported, which is normally nothing.
 */
function chargeFor(
  reservation: Reservation,
  billed: boolean,
  reported: Usage | undefined,
  final: boolean,
): { usage: Usage; usageBasis: UsageBasis } {
  if (!billed || (reported !== undefined && final && totalTokens(reported) > 0)) {
    return { usage: reported ?? ZERO_USAGE, usageBasis: "reported" };
  }
  // Cache tokens come in the same report as the input count, so beside them a zero input is a
  // count, of a prompt served wholly from cache, and not a missing one.
  const inputSeen =
    reported !== undefined && (reported.inputTokens > 0 || reported.cacheTokens > 0);
  return {
    usage: {
      inputTokens: inputSeen ? reported.inputTokens : reservation.estInputTokens,
      outputTokens: Math.max(reported?.outputTokens ?? 0, reservation.maxOutputTokens),
      cacheTokens: reported?.cacheTokens ?? 0,
      ...(reported?.cacheReadTokens !== undefined && { cacheReadTokens: reported.cacheReadTokens }),
      ...(reported?.cacheWriteTokens !== undefined && {
        cacheWriteTokens: reported.cacheWriteTokens,
      }),
    },
    usageBasis: "reserved",
  };
}

/**
 * Builds the request handler. It uses web-standard Request and Response, so it runs on Node 24
 * and Bun. `serveProxy` in server.ts wraps it in an HTTP listener.
 *
 * What it does for each request:
 * 1. Reads the run token from `x-api-key` or `Authorization: Bearer` and looks it up. A lease's
 *    token is also checked against the live lease table (`live`), and a run its caller holds
 *    (`held`) waits, or is refused with a 503.
 * 2. Checks the provider, the path and the model against the run's grant.
 * 3. Reserves budget for the worst case, or refuses. The reservation re-checks that the run is
 *    still alive, and nothing is awaited between it and sending the request.
 * 4. Replaces the client's credentials with the real key and forwards the request.
 * 5. Streams the response back byte for byte, counting usage as it passes.
 * 6. Charges the run what the provider reported, or the reservation where it reported nothing
 *    (see `chargeFor`).
 */
export function createModelProxy(opts: ProxyOptions): (req: Request) => Promise<Response> {
  const doFetch = opts.fetch ?? fetch;
  const now = opts.now ?? (() => Date.now());
  const maxBody = opts.maxBodyBytes ?? 32 * 1024 * 1024;
  const defaultOut = opts.defaultMaxOutputTokens ?? 16_384;
  const bytesPerToken = opts.bytesPerToken ?? 3;
  /** `held`'s answer. One that can't be had holds the run: nothing is spent unchecked. */
  const heldFor = async (runId: string | undefined): Promise<string | undefined> => {
    if (!opts.held) return undefined;
    try {
      return await opts.held(runId);
    } catch (error) {
      return `the proxy can't tell whether this run may spend: ${error instanceof Error ? error.message : String(error)}`;
    }
  };

  return async function handle(req: Request): Promise<Response> {
    const started = now();
    const url = new URL(req.url);
    const record = (r: Partial<UsageRecord> & { status: number; outcome: Outcome }): void => {
      if (r.runId && r.outcome.startsWith("refused_")) opts.registry.countRefusal(r.runId);
      opts.onUsage?.({
        ts: started,
        runId: null,
        provider: null,
        model: null,
        path: url.pathname,
        streamed: false,
        usage: ZERO_USAGE,
        usageBasis: "reported",
        durationMs: now() - started,
        ...r,
      });
    };

    const seg = /^\/(anthropic|openai|gemini)(\/.*)?$/.exec(url.pathname);
    if (!seg) {
      const key = clientToken(req.headers, "anthropic");
      const owner = key ? await opts.registry.lookup(key) : undefined;
      record({ runId: owner?.runId ?? null, status: 404, outcome: "refused_path" });
      return jsonError(404, "not_found", "unknown route");
    }
    const provider = seg[1] as Provider;
    const subPath = (seg[2] ?? "").replace(/(^|[^/])\/+$/, "$1") || "/";

    const token = clientToken(req.headers, provider);
    if (!token) {
      record({ status: 401, outcome: "refused_auth", provider });
      return jsonError(401, "authentication_error", "missing run token");
    }
    const found = await opts.registry.lookup(token);
    if (!found.ok) {
      const held = found.reason === "unknown" ? await heldFor(undefined) : undefined;
      if (held !== undefined) {
        record({ status: 503, outcome: "refused_unavailable", provider });
        return jsonError(503, "api_error", held);
      }
      record({ runId: found.runId ?? null, status: 401, outcome: "refused_auth", provider });
      return jsonError(401, "authentication_error", "invalid or expired run token");
    }
    const { runId, grant } = found;
    const base = { runId, provider };
    if (found.lease) {
      let live = false;
      try {
        live = opts.live ? await opts.live({ runId, leaseId: found.lease.leaseId }) : true;
      } catch {
        // A lease table that can't be read vouches for nothing.
        live = false;
      }
      if (!live) {
        record({ ...base, status: 401, outcome: "refused_auth" });
        return jsonError(401, "authentication_error", "invalid or expired run token");
      }
    }
    const held = await heldFor(runId);
    if (held !== undefined) {
      record({ ...base, status: 503, outcome: "refused_unavailable" });
      return jsonError(503, "api_error", held);
    }

    if (!grant.providers.includes(provider)) {
      record({ ...base, status: 403, outcome: "refused_provider" });
      return jsonError(403, "permission_error", `run may not use ${provider}`);
    }
    const upstream = opts.upstreams[provider];
    if (!upstream) {
      record({ ...base, status: 503, outcome: "refused_unconfigured" });
      return jsonError(503, "api_error", `${provider} is not configured on the proxy`);
    }

    const route =
      SAFE_PATH.test(subPath) && !subPath.split("/").some((s) => s === ".." || s === ".")
        ? ROUTES[provider].find((r) => r.method === req.method && r.pattern.test(subPath))
        : undefined;
    if (!route) {
      record({ ...base, status: 403, outcome: "refused_path" });
      return jsonError(403, "permission_error", "path or method not allowed");
    }

    let bodyBytes: Uint8Array | undefined;
    let model: string | null = null;
    let reservation: Reservation | undefined;

    if (req.method === "POST") {
      const raw = await readBounded(req, maxBody);
      if (raw === "too_large") {
        record({ ...base, status: 413, outcome: "refused_body" });
        return jsonError(413, "request_too_large", "request body too large");
      }
      bodyBytes = raw;
      let parsed: Record<string, unknown>;
      try {
        const v: unknown = JSON.parse(new TextDecoder().decode(raw));
        if (typeof v !== "object" || v === null || Array.isArray(v))
          throw new Error("not an object");
        parsed = v as Record<string, unknown>;
        // Forward exactly the object whose resource references and budget we validate.
        if (provider === "gemini") bodyBytes = new TextEncoder().encode(JSON.stringify(parsed));
      } catch {
        record({ ...base, status: 400, outcome: "refused_body" });
        return jsonError(400, "invalid_request_error", "body must be a JSON object");
      }
      if (route.needsModel) {
        model = route.modelInPath
          ? (route.pattern.exec(subPath)?.[1] ?? null)
          : typeof parsed.model === "string"
            ? parsed.model
            : null;
        if (!model || !modelMatches(grant.models, model, provider)) {
          record({ ...base, model, status: 403, outcome: "refused_model" });
          return jsonError(403, "permission_error", "model not allowed for this run");
        }
        if (provider === "gemini") {
          const error = geminiRequestError(parsed, url);
          if (error) {
            record({ ...base, model, status: 400, outcome: "refused_body" });
            return jsonError(400, "invalid_request_error", error);
          }
        }
        const reserved = opts.registry.reserve(
          runId,
          model,
          route.billable ? Math.ceil(raw.byteLength / bytesPerToken) : 0,
          route.billable ? requestedOutput(provider, parsed, defaultOut) : 0,
          provider,
          found.lease?.id,
        );
        if (!reserved.ok) {
          if (reserved.code === "unavailable") {
            // Nothing is sent that the run's account couldn't record (H6), or while it is held.
            record({ ...base, model, status: 503, outcome: "refused_unavailable" });
            return jsonError(503, "api_error", reserved.reason);
          }
          if (reserved.code !== "budget") {
            // Revoked or expired while the body was being read: same answer as at the door.
            record({ ...base, model, status: 401, outcome: "refused_auth" });
            return jsonError(401, "authentication_error", "invalid or expired run token");
          }
          record({ ...base, model, status: 402, outcome: "refused_budget" });
          return jsonError(402, "budget_exceeded", reserved.reason);
        }
        reservation = reserved.reservation;
      }
    }

    const headers = new Headers();
    for (const [k, v] of req.headers) {
      if (!STRIP_REQUEST_HEADERS.has(k.toLowerCase())) headers.set(k, v);
    }
    headers.set("accept-encoding", "identity");
    if (provider === "anthropic") headers.set("x-api-key", upstream.apiKey);
    else if (provider === "gemini") headers.set("x-goog-api-key", upstream.apiKey);
    else headers.set("authorization", `Bearer ${upstream.apiKey}`);

    const abort = new AbortController();
    const onReqAbort = () => abort.abort();
    if (req.signal.aborted) abort.abort();
    else req.signal.addEventListener("abort", onReqAbort, { once: true });

    let finished = false;
    /**
     * Settles the request once. `reported` is the usage the provider stated, if any, and
     * `final` says whether that was its closing figure. `answered` is false when the provider
     * never answered or answered with an error: nothing was generated, so nothing is assumed.
     */
    const finish = (
      status: number,
      outcome: Outcome,
      streamed: boolean,
      reported: Usage | undefined,
      final: boolean,
    ): void => {
      if (finished) return;
      finished = true;
      req.signal.removeEventListener("abort", onReqAbort);
      const answered = status >= 200 && status < 300;
      const charge = reservation
        ? chargeFor(reservation, answered && route.billable, reported, final)
        : { usage: reported ?? ZERO_USAGE, usageBasis: "reported" as const };
      if (reservation) opts.registry.settle(reservation, model, charge.usage, provider);
      record({ ...base, model, status, outcome, streamed, ...charge });
    };

    let res: Response;
    try {
      const target = new URL(upstream.baseUrl);
      // Keep a gateway prefix, but let the allowed request path supply the API version.
      let prefix = target.pathname.replace(/(^|[^/])\/+$/, "$1");
      if (subPath.startsWith("/v1/")) prefix = prefix.replace(/\/v1$/, "");
      target.pathname = prefix + subPath;
      target.search = url.search;
      // Never follow redirects: a redirect would carry the real key to whatever host it names.
      const init: RequestInit = {
        method: req.method,
        headers,
        signal: abort.signal,
        redirect: "manual",
      };
      if (bodyBytes) init.body = bodyBytes as unknown as WebBody;
      res = await doFetch(target.href, init);
    } catch {
      finish(502, req.signal.aborted ? "client_closed" : "upstream_error", false, undefined, false);
      return jsonError(502, "api_error", "upstream unreachable");
    }

    const outHeaders = new Headers();
    for (const [k, v] of res.headers) {
      if (!STRIP_RESPONSE_HEADERS.has(k.toLowerCase())) outHeaders.set(k, v);
    }
    const isSse = (res.headers.get("content-type") ?? "").includes("text/event-stream");

    if (!res.body) {
      finish(res.status, "ok", false, undefined, false);
      return new Response(null, { status: res.status, headers: outHeaders });
    }

    if (!isSse) {
      let buf: Uint8Array;
      try {
        buf = new Uint8Array(await res.arrayBuffer());
      } catch {
        finish(
          res.status,
          req.signal.aborted ? "client_closed" : "upstream_error",
          false,
          undefined,
          false,
        );
        return jsonError(502, "api_error", "upstream response failed");
      }
      let usage: Usage | undefined;
      try {
        usage = extractUsage(provider, JSON.parse(new TextDecoder().decode(buf)));
      } catch {
        // Not JSON, so no usage was reported.
      }
      // A whole body is the whole answer: whatever usage it carries is final.
      finish(res.status, "ok", false, usage, true);
      return new Response(buf as unknown as WebBody, { status: res.status, headers: outHeaders });
    }

    // Streaming: pass bytes through untouched, watching usage on the side.
    const tracker = new SseUsageTracker(provider);
    const reader = res.body.getReader();
    const settledBefore = opts.registry.settledTokens(runId);
    const limit = opts.registry.maxTokens(runId);
    const stageLimit =
      reservation?.stageLeaseId === undefined
        ? undefined
        : opts.registry.stageTokensRemaining(runId, reservation.stageLeaseId);
    const settledUsdBefore = opts.registry.settledUsd(runId);
    const usdLimit = opts.registry.maxUsd(runId);
    const streamPrice = model ? opts.registry.priceOf(model, provider) : undefined;
    const stream = new ReadableStream<Uint8Array>({
      async pull(controller) {
        try {
          const { done, value } = await reader.read();
          if (done) {
            finish(res.status, "ok", true, tracker.usage, tracker.final);
            controller.close();
            return;
          }
          tracker.push(value);
          controller.enqueue(value);
          const tokens = totalTokens(tracker.usage);
          const overTokens = settledBefore + tokens > limit;
          const overStage = stageLimit !== undefined && tokens > stageLimit;
          const overUsd =
            usdLimit !== undefined &&
            streamPrice !== undefined &&
            settledUsdBefore + usageCostUsd(streamPrice, tracker.usage) > usdLimit;
          if (overTokens || overStage || overUsd) {
            const msg = `event: error\ndata: ${JSON.stringify({
              type: "error",
              error: {
                type: "budget_exceeded",
                message:
                  !overTokens && overStage && !overUsd
                    ? "stage token budget used up"
                    : "run budget used up",
              },
            })}\n\n`;
            controller.enqueue(new TextEncoder().encode(msg));
            abort.abort();
            finish(res.status, "cut_budget", true, tracker.usage, tracker.final);
            controller.close();
          }
        } catch (err) {
          finish(res.status, "upstream_error", true, tracker.usage, tracker.final);
          controller.error(err);
        }
      },
      cancel() {
        abort.abort();
        finish(res.status, "client_closed", true, tracker.usage, tracker.final);
      },
    });
    return new Response(stream, { status: res.status, headers: outHeaders });
  };
}
