/**
 * P2-F76: what a team policy floor checked is exactly what is applied (P2-R1 H1, H2, H3).
 *
 * - H1: a `gate` stage checks its declared input, not the run's newest change, and an effect a
 *   required gate kind guards runs only on a hash a satisfied pass of that kind checked.
 * - H2: an effector the policy wants approved first (`before_effectors`) needs a person's
 *   approval: earned autonomy never satisfies it, and the approval stays open for a person.
 * - H3: `never_auto.paths` reads every git change the approval binds, by hash, not the run's
 *   newest change; a change whose paths can't be read is approved by a person.
 */
import type { FactoryEvent, TeamPolicySpec } from "@agentrail/contracts";
import { describe, expect, it } from "vitest";
import { SYSTEM } from "../src/domain.ts";
import {
  type ChangeStats,
  type CompiledFactory,
  type CompiledWorkflow,
  compileFactory,
  configDigestOf,
  type FactoryDocument,
  type RunConfig,
  runStream,
  simpleApprovalPolicies,
} from "../src/index.ts";
import {
  autoAuthoritySnapshot,
  autoSetupOptions,
  factoryYaml,
  loadAgent,
  reviewer,
  runnerYaml,
  setup,
  vetoesOf,
} from "./fixture.ts";
import { policyView } from "./policy-fixture.ts";

const workflow = (name: string, spec: Record<string, unknown>): FactoryDocument => ({
  file: `.factory/workflows/${name}.yaml`,
  data: {
    apiVersion: "factory/v1beta1",
    kind: "WorkflowTemplate",
    metadata: { name, version: 1 },
    spec,
  },
});

async function compile(docs: FactoryDocument[], policy?: TeamPolicySpec) {
  const result = await compileFactory([factoryYaml(), runnerYaml, ...docs], {
    loadAgent,
    ...(policy === undefined ? {} : { teamPolicy: policyView(policy) }),
  });
  if (!result.ok) throw new Error(JSON.stringify(result.error, null, 2));
  return result.value;
}

/** A factory whose one workflow's config is `patch`ed after compile (what compile can't make). */
function patched(
  factory: CompiledFactory,
  name: string,
  patch: Partial<RunConfig>,
): CompiledFactory {
  const base = factory.get(name) as CompiledWorkflow;
  const { configDigest: _old, ...config } = { ...base, ...patch };
  const workflow: CompiledWorkflow = { ...config, configDigest: configDigestOf(config) };
  return {
    workflows: [workflow],
    intake: factory.intake,
    get: (n) => (n === name ? workflow : undefined),
  };
}

const artifactHash = (events: FactoryEvent[], name: string) =>
  events.flatMap((e) =>
    e.type === "artifact.recorded" && e.typeVersion === 1 && e.payload.manifest.name === name
      ? [e.payload.manifest.hash]
      : [],
  );

const lastDetail = (events: FactoryEvent[]) => {
  const last = events.filter((e) => e.type === "run.status_changed").at(-1);
  return last?.type === "run.status_changed" ? last.payload.detail : undefined;
};

// ─── H1 ─────────────────────────────────────────────────────────────────────────────────────

/** Two changes, `a` then `b`; a gate stage checks `a` after both exist, and `a` is applied. */
const twoChanges = workflow("acme.two-changes", {
  artifacts: { a: { type: "git/change" }, b: { type: "git/change" } },
  stages: [
    { id: "make_a", kind: "agent", outputs: ["a"] },
    { id: "make_b", kind: "agent", outputs: ["b"] },
    { id: "check_a", kind: "gate", gates: ["secrets"], input: "a" },
    { id: "ship_a", kind: "effect", effector: "github.open_pull_request", input: "a" },
  ],
  gates: { secrets: { kind: "builtin.secret_scan", enforcement: "hard_mandatory" } },
});

const SECRET_SCAN_REQUIRED: TeamPolicySpec = {
  floors: {
    gates: [{ kind: "builtin.secret_scan", enforcement: "hard_mandatory", required: true }],
  },
};

describe("a required gate checks what is applied (H1)", () => {
  it("compiles the gate stage's declared input as checked, and checks that same change at run time", async () => {
    const factory = await compile([twoChanges], SECRET_SCAN_REQUIRED);
    const t = await setup({ factory, specsFrom: "acme.two-changes" });
    const runId = await t.submit({ workflow: "acme.two-changes" });
    await t.drain();
    const events = await t.events(runId);
    const [a] = artifactHash(events, "a");
    const [b] = artifactHash(events, "b");
    expect(a).toBeDefined();
    expect(b).toBeDefined();
    expect(a).not.toBe(b);
    // The gate stage's pass was over `a`, the change it names, though `b` is newer.
    const checked = t.gates.requests.filter((r) => r.stage.id === "check_a");
    expect(checked.map((r) => r.change.hash)).toEqual([a]);
    // And the effect applied that same `a`.
    const shipped = t.effectors.calls.filter((c) => c.stage.id === "ship_a");
    expect(shipped.map((c) => c.change?.hash)).toEqual([a]);
    expect((await t.view(runId)).status).toBe("succeeded");
    expect((await t.checkLog()).matches).toBe(true);
  });

  it("blocks an effect whose applied change no satisfied pass of a required kind checked", async () => {
    // The pinned config requires a dedupe gate that nothing runs: compile would refuse it, so
    // the config is patched, as a config compiled by a version with a looser compile would be.
    const base = await compile([]);
    const factory = patched(base, "dev.issue-to-pr", {
      teamPolicy: { version: 5, digest: `sha256:${"5".repeat(64)}` },
      policy: {
        floors: { gates: [{ kind: "builtin.dedupe", enforcement: "advisory", required: true }] },
      },
    });
    const t = await setup({ factory });
    const runId = await t.submit();
    await t.drain();
    const v = await t.view(runId);
    expect(v.current).toMatchObject({ kind: "blocked", reason: "policy_denied" });
    expect(v.current.kind === "blocked" && v.current.stage?.id).toBe("open_pr");
    expect(lastDetail(await t.events(runId))).toContain(
      "Team policy v5 requires a builtin.dedupe gate to check the change github.open_pull_request applies (change, sha256:",
    );
    // Only the issue's status comment went out: nothing applied the change.
    expect(t.effectors.calls.map((c) => c.effect)).toEqual(["github.comment"]);
  });
});

// ─── H2 ─────────────────────────────────────────────────────────────────────────────────────

/** The built-in workflow with earned autonomy for low-risk work. */
const autonomous = (): FactoryDocument => ({
  file: ".factory/workflows/web.yaml",
  data: {
    apiVersion: "factory/v1beta1",
    kind: "WorkflowTemplate",
    metadata: { name: "web.issue-to-pr", version: 1 },
    extends: "dev.issue-to-pr@1",
    spec: { autonomy: { mode: "auto", scope: { tiers: ["low"] } } },
  },
});

describe("an effector the policy guards needs a person's approval (H2)", () => {
  it("never auto-approves what a guarded effector applies, and calls it only after a person approves", async () => {
    for (const effector of ["github.merge_pull_request", "github.mark_ready"]) {
      const factory = await compile([autonomous()], {
        floors: { approvals: { before_effectors: [effector] } },
      });
      const t = await setup({
        factory,
        approvals: simpleApprovalPolicies({ autoApprove: true, approvers: [reviewer] }),
        ...autoSetupOptions(),
      });
      const runId = await t.submit({ workflow: "web.issue-to-pr" });
      await t.drain();
      const v = await t.view(runId);
      // The review waits for a person; the veto is logged in the redacted authority snapshot.
      expect(v.status, effector).toBe("awaiting_approval");
      expect((await t.types(runId)).includes("approval.auto_approved"), effector).toBe(false);
      expect(vetoesOf(await t.events(runId)).join(" "), effector).toContain(
        `team policy v4 lets ${effector} run only after a person approves change`,
      );
      expect(lastDetail(await t.events(runId)), effector).not.toContain(
        "Autonomy would have approved",
      );
      expect(
        t.effectors.calls.some((c) => c.effect === effector),
        effector,
      ).toBe(false);
      // A person approves the exact change: the guarded effector runs.
      expect((await t.decide(runId, "approve", reviewer)).ok, effector).toBe(true);
      await t.drain();
      expect(t.effectors.calls.filter((c) => c.effect === effector).length, effector).toBe(1);
    }
  });
});

describe("a guarded effector applying a loop's best (H2)", () => {
  /** A search loop picks one `change`; both effects name it as `search.best`. */
  const searchThenMerge = (fanoutGates: string[] = []) =>
    workflow("acme.search", {
      defaults: { limits: { max_cost_usd: 5, max_hours: 1 } },
      gates: { secrets: { kind: "builtin.secret_scan", enforcement: "hard_mandatory" } },
      artifacts: { triage: { type: "factory/triage" }, change: { type: "git/change" } },
      stages: [
        { id: "triage", kind: "agent", outputs: ["triage"] },
        {
          id: "search",
          kind: "loop",
          max_iterations: 2,
          until: "search.generation >= 2",
          body: [
            {
              id: "generate",
              kind: "fanout",
              width: 2,
              stage: {
                kind: "agent",
                agent: "implement",
                permissions: "workspace_write",
                outputs: ["change"],
              },
              select: { strategy: "best_by", by: "-diff.lines" },
              ...(fanoutGates.length > 0 && { gates: fanoutGates }),
            },
          ],
        },
        { id: "review", kind: "approval", policy: "review" },
        {
          id: "open_pr",
          kind: "effect",
          effector: "github.open_pull_request",
          input: "search.best",
        },
        {
          id: "merge",
          kind: "effect",
          effector: "github.merge_pull_request",
          input: "search.best",
        },
      ],
      approvals: {
        review: {
          approvers: { resolver: "codeowners" },
          count: 1,
          exclude: ["requester", "run_initiator", "agent", "last_pusher"],
          binds_to: "change",
        },
      },
      autonomy: { mode: "auto", scope: { tiers: ["low"] } },
    });

  it("compiles as approved first, keeps the approval for a person, and merges after one approves", async () => {
    const factory = await compile([searchThenMerge()], {
      floors: { approvals: { before_effectors: ["github.merge_pull_request"] } },
    });
    const t = await setup({
      factory,
      approvals: simpleApprovalPolicies({ autoApprove: true, approvers: [reviewer] }),
      ...autoSetupOptions(),
    });
    const runId = await t.submit({ workflow: "acme.search" });
    await t.drain();
    expect((await t.view(runId)).status).toBe("awaiting_approval");
    expect((await t.types(runId)).includes("approval.auto_approved")).toBe(false);
    expect(vetoesOf(await t.events(runId)).join(" ")).toContain(
      "team policy v4 lets github.merge_pull_request run only after a person approves change",
    );
    expect((await t.decide(runId, "approve", reviewer)).ok).toBe(true);
    await t.drain();
    const best = (await t.view(runId)).loopResults?.search?.best?.hash;
    expect(best).toBeDefined();
    const merges = t.effectors.calls.filter((c) => c.effect === "github.merge_pull_request");
    expect(merges.map((c) => c.artifactHash)).toEqual([best]);
    expect((await t.view(runId)).status).toBe("succeeded");
  });

  it("is refused when no required gate checks the change the loop selects, and runs when its fanout does", async () => {
    await expect(compile([searchThenMerge()], SECRET_SCAN_REQUIRED)).rejects.toThrow(
      "stage merge applies change, which no builtin.secret_scan gate checks first",
    );
    const factory = await compile([searchThenMerge(["secrets"])], SECRET_SCAN_REQUIRED);
    const t = await setup({ factory, specsFrom: "acme.search" });
    const runId = await t.submit({ workflow: "acme.search" });
    await t.drain();
    expect((await t.decide(runId, "approve", reviewer)).ok).toBe(true);
    await t.drain();
    expect((await t.view(runId)).status, lastDetail(await t.events(runId))).toBe("succeeded");
    expect(t.effectors.calls.filter((c) => c.effect === "github.merge_pull_request")).toHaveLength(
      1,
    );
  });
});

// ─── H3 ─────────────────────────────────────────────────────────────────────────────────────

/** Two changes; the review binds the earlier one (or both); autonomy may approve it. */
const reviewOf = (binds: string | string[]) =>
  workflow("acme.review", {
    artifacts: {
      triage: { type: "factory/triage" },
      a: { type: "git/change" },
      b: { type: "git/change" },
    },
    stages: [
      { id: "triage", kind: "agent", outputs: ["triage"] },
      { id: "make_a", kind: "agent", outputs: ["a"] },
      { id: "make_b", kind: "agent", outputs: ["b"] },
      { id: "review", kind: "approval", policy: "review" },
    ],
    approvals: {
      review: {
        approvers: { resolver: "codeowners" },
        count: 1,
        exclude: ["requester", "run_initiator", "agent", "last_pusher"],
        binds_to: binds,
      },
    },
    autonomy: { mode: "auto", scope: { tiers: ["low"] } },
  });

describe("never_auto.paths reads what the approval binds (H3)", () => {
  /** `a` touches infra/; `b`, the newer one, touches only src/. */
  const paths = new Map<string, ChangeStats>();
  const infra: ChangeStats = { paths: ["infra/main.tf"], linesChanged: 3, filesChanged: 1 };
  const src: ChangeStats = { paths: ["src/app.ts"], linesChanged: 3, filesChanged: 1 };
  const describeChange = async (git: { headSha: string }) => {
    if (!paths.has(git.headSha)) paths.set(git.headSha, paths.size === 0 ? infra : src);
    return paths.get(git.headSha);
  };

  for (const binds of ["a", ["a", "b"]] as const) {
    it(`waits for a person when the bound ${Array.isArray(binds) ? "changes include" : "change is"} the one touching a listed path`, async () => {
      paths.clear();
      const run = async (policy?: TeamPolicySpec) => {
        const factory = await compile([reviewOf(binds as string | string[])], policy);
        const t = await setup({
          factory,
          approvals: simpleApprovalPolicies({ autoApprove: true, approvers: [reviewer] }),
          ...autoSetupOptions({ engine: { describeChange } }),
        });
        const runId = await t.submit({ workflow: "acme.review" });
        await t.drain();
        return { t, runId };
      };
      // Without the policy, autonomy approves it.
      const free = await run();
      expect((await free.t.types(free.runId)).includes("approval.auto_approved")).toBe(true);
      paths.clear();
      const { t, runId } = await run({ floors: { never_auto: { paths: ["infra/**"] } } });
      expect((await t.view(runId)).status).toBe("awaiting_approval");
      expect((await t.types(runId)).includes("approval.auto_approved")).toBe(false);
      expect(vetoesOf(await t.events(runId)).join(" ")).toContain(
        "team policy v4 never auto-approves a change touching infra/main.tf",
      );
    });
  }

  it("auto-approves the same two changes after a restart before the review opens", async () => {
    const factory = await compile([reviewOf(["a", "b"])], {
      floors: { never_auto: { paths: ["infra/**"] } },
    });
    const approvals = simpleApprovalPolicies({ autoApprove: true, approvers: [reviewer] });
    const stopped = new Error("coordinator stopped before opening the approval");
    const first = await setup({
      factory,
      approvals,
      change: src,
      ...autoSetupOptions({
        scheduler: {
          async resolverInputs() {
            throw stopped;
          },
        },
      }),
    });
    const runId = await first.submit({ workflow: "acme.review" });
    await expect(first.drain()).rejects.toThrow(stopped.message);
    const pending = (await first.view(runId)).current;
    if (pending.kind !== "approval" || pending.approvalId !== undefined)
      throw new Error("expected an approval awaiting its opening command");
    const warm = await first.engine.preview(
      runId,
      {
        type: "open_approval",
        stage: pending.stage,
        resolver: {},
        authority: autoAuthoritySnapshot,
        autoDispatchAvailable: true,
      },
      SYSTEM.coordinator,
    );
    expect("facts" in warm && warm.facts.map((fact) => fact.type)).toContain(
      "approval.auto_approved",
    );

    const described: string[] = [];
    const restarted = await setup({
      store: first.store,
      blobs: first.blobs,
      clock: first.clock,
      factory,
      approvals,
      ...autoSetupOptions({
        engine: {
          async describeChange(git) {
            described.push(git.headSha);
            return src;
          },
        },
      }),
    });
    await restarted.drain();
    expect(await restarted.types(runId)).toContain("approval.auto_approved");
    const { artifacts } = await restarted.view(runId);
    expect(described.sort()).toEqual([artifacts.a?.git?.commit, artifacts.b?.git?.commit].sort());
  });

  it("restores descriptions for both changes in an already open approval", async () => {
    const factory = await compile([reviewOf(["a", "b"])]);
    const first = await setup({ factory });
    const runId = await first.submit({ workflow: "acme.review" });
    await first.drain();
    const before = await first.view(runId);
    expect(Object.values(before.approvals)).toMatchObject([
      { status: "open", bindsTo: [{ name: "a" }, { name: "b" }] },
    ]);

    const restarted = await setup({
      store: first.store,
      blobs: first.blobs,
      clock: first.clock,
      factory,
    });
    await restarted.engine.prepare(runId);
    for (const binding of Object.values(before.approvals).flatMap((a) => a.bindsTo)) {
      expect(restarted.engine.deps.contents.stats(binding.hash)).toEqual(
        first.engine.deps.contents.stats(binding.hash),
      );
    }
  });

  it("retries each unreadable approval change after 30 seconds", async () => {
    const factory = await compile([reviewOf(["a", "b"])]);
    const first = await setup({ factory });
    const runId = await first.submit({ workflow: "acme.review" });
    await first.drain();
    const { approvals, artifacts } = await first.view(runId);
    expect(Object.values(approvals)).toMatchObject([{ status: "open" }]);
    const commits = [artifacts.a?.git?.commit, artifacts.b?.git?.commit].sort();

    const described: string[] = [];
    let result: ChangeStats | undefined;
    const restarted = await setup({
      store: first.store,
      blobs: first.blobs,
      clock: first.clock,
      factory,
      engine: {
        async describeChange(git) {
          described.push(git.headSha);
          return result;
        },
      },
    });
    const check = async (key: string) =>
      expect(
        await restarted.engine.handle({
          key,
          stream: runStream(runId),
          actor: SYSTEM.coordinator,
          body: { type: "dependency_check" },
        }),
      ).toMatchObject({ ok: true });

    await check("first");
    expect(described.sort()).toEqual(commits);
    restarted.clock.now += 29_999;
    await check("before-retry");
    expect(described.sort()).toEqual(commits);

    result = src;
    restarted.clock.now += 1;
    await check("retry");
    const twice = [...commits, ...commits].sort();
    expect(described.sort()).toEqual(twice);

    restarted.clock.now += 30_000;
    await check("after-success");
    expect(described.sort()).toEqual(twice);
  });

  it("waits for a person when a pinned pattern can't be parsed: a restriction never reads as none (M8)", async () => {
    const base = await compile([reviewOf("a")]);
    const pattern = `${"{one,two}/".repeat(10)}*.md`;
    const factory = patched(base, "acme.review", {
      teamPolicy: { version: 8, digest: `sha256:${"8".repeat(64)}` },
      policy: { floors: { never_auto: { paths: [pattern] } } },
    });
    const t = await setup({
      factory,
      approvals: simpleApprovalPolicies({ autoApprove: true, approvers: [reviewer] }),
      ...autoSetupOptions(),
    });
    const runId = await t.submit({ workflow: "acme.review" });
    await t.drain();
    expect((await t.view(runId)).status).toBe("awaiting_approval");
    expect((await t.types(runId)).includes("approval.auto_approved")).toBe(false);
    expect(vetoesOf(await t.events(runId)).join(" ")).toContain(
      `its pattern ${pattern} can't be read`,
    );
  });

  it("waits for a person when a bound change's paths can't be read", async () => {
    const factory = await compile([reviewOf("a")], {
      floors: { never_auto: { paths: ["infra/**"] } },
    });
    // The first change is never described; the newer one touches only src/.
    const seen: string[] = [];
    const t = await setup({
      factory,
      approvals: simpleApprovalPolicies({ autoApprove: true, approvers: [reviewer] }),
      ...autoSetupOptions({
        engine: {
          describeChange: async (git) => {
            if (!seen.includes(git.headSha)) seen.push(git.headSha);
            return seen.indexOf(git.headSha) === 0
              ? undefined
              : { paths: ["src/app.ts"], linesChanged: 1, filesChanged: 1 };
          },
        },
      }),
    });
    const runId = await t.submit({ workflow: "acme.review" });
    await t.drain();
    expect((await t.view(runId)).status).toBe("awaiting_approval");
    expect(vetoesOf(await t.events(runId)).join(" ")).toContain("couldn't be read");
  });
});
