/**
 * Team policy floors at compile time (ADR-0019 §4, P2-40a). A workflow compiled on the
 * coordinator under a `TeamPolicy` is brought up to its floors here:
 *
 * - **Raised** (what has an order): a gate's enforcement, an approval policy's exclusions and
 *   count, the autonomy scope (`never_auto` tiers and classes taken out of it), and the task
 *   profiles a run may be given (`allow.profiles`). Each raise is recorded (`FloorRaise`), so the
 *   compiled config says what changed (`RunConfig.floors`, for `factory explain`), and `factory
 *   validate --team-policy` reports each one as an error at the same place.
 * - **Refused** (what has no order): an effect that applies a `git/change` no gate of a required
 *   kind checked first, an effector the policy wants approved with no approval bound to what it
 *   applies, a quorum whose counts add up to less than the floor, and a harness, model, provider
 *   or profile the policy doesn't allow, named as a literal. A `{{ }}` template isn't refused
 *   here: it is checked when its stage starts (the decider's `policy_denied`).
 *
 * Pure over what compile gathered for one workflow. The caller applies the returned copies.
 */
import type {
  ApprovalPolicySpec,
  ArtifactDecl,
  Autonomy,
  Defaults,
  Enforcement,
  Exclusion,
  GateSpec,
  NeverAuto,
  PolicyAllow,
  Stage,
  TaskProfileSpec,
  TeamPolicyPin,
  TeamPolicySpec,
} from "@agentrail/contracts";
import { meetsAutonomyFloors } from "@agentrail/contracts";
import { isTemplate } from "./cel.ts";
import type { AgentDefinition } from "./contract.ts";
import { mergedGates } from "./fanout.ts";

/** What one floor changed in a compiled workflow. */
export type FloorRaise = {
  /** Which floor raised it. */
  floor:
    | "gates.enforcement"
    | "approvals.exclude"
    | "approvals.min_count"
    | `autonomy.${"min_runs" | "audit_sample" | "reverts_14d" | "demote_on"}`
    | "never_auto"
    | "allow.profiles";
  /** Where the raised value is written: its file and JSON Pointer. */
  file: string;
  path: string;
  /** The gate, approval policy or profile, or `autonomy`. */
  subject: string;
  from: unknown;
  to: unknown;
  /** The sentence `factory explain` and `factory validate` show. */
  message: string;
};

/** A place where a workflow is below a floor that can't be raised. */
export type FloorRefusal = {
  file: string;
  path: ReadonlyArray<string | number>;
  code:
    | "team_policy_required_gate"
    | "team_policy_approval_before"
    | "team_policy_autonomy"
    | "team_policy_min_count"
    | "team_policy_not_allowed";
  message: string;
};

/** The order of enforcement, lowest first. */
export const ENFORCEMENT_ORDER: readonly Enforcement[] = [
  "shadow",
  "advisory",
  "soft_mandatory",
  "hard_mandatory",
];
export const enforcementRank = (e: Enforcement | undefined) =>
  e === undefined ? ENFORCEMENT_ORDER.length - 1 : ENFORCEMENT_ORDER.indexOf(e);

/** What an approval policy with no `exclude` excludes. */
export const ALL_EXCLUSIONS: readonly Exclusion[] = [
  "requester",
  "run_initiator",
  "agent",
  "last_pusher",
];

/** The harness a stage runs with when nothing names one (decide.ts's `resolveAgent`). */
export const FALLBACK_HARNESS = "claude-code";

// ─── What the policy allows ─────────────────────────────────────────────────────────────────────

/**
 * Whether every string `inner` matches is also matched by `outer`, where `*` in either matches
 * any run of characters. `inner`'s `*` is a symbol only an `outer` `*` can cover, so the answer
 * is never yes when some match of `inner` falls outside `outer` (`openai/*` isn't within
 * `openai/gpt-6.2*`).
 */
export function selectorWithin(outer: string, inner: string): boolean {
  let prev: boolean[] = new Array(inner.length + 1).fill(false);
  prev[0] = true;
  for (let i = 1; i <= outer.length; i++) {
    const o = outer[i - 1];
    const cur: boolean[] = new Array(inner.length + 1).fill(false);
    cur[0] = prev[0] === true && o === "*";
    for (let j = 1; j <= inner.length; j++) {
      if (o === "*") cur[j] = prev[j] === true || cur[j - 1] === true;
      else cur[j] = prev[j - 1] === true && inner[j - 1] !== "*" && inner[j - 1] === o;
    }
    prev = cur;
  }
  return prev[inner.length] === true;
}

export const harnessAllowed = (allow: PolicyAllow | undefined, harness: string) =>
  allow?.harnesses === undefined || allow.harnesses.includes(harness);

/**
 * Whether a model selector is allowed: its vendor (before the `/`) is one of `providers`, when
 * the policy lists them, and every model it can name matches one of `models`, when it lists them.
 * A selector with no vendor, or a vendor with a `*`, is allowed only when `providers` isn't set.
 */
export function modelAllowed(allow: PolicyAllow | undefined, model: string): boolean {
  if (allow?.providers !== undefined) {
    const slash = model.indexOf("/");
    const vendor = slash === -1 ? undefined : model.slice(0, slash);
    if (vendor === undefined || vendor.includes("*") || !allow.providers.includes(vendor))
      return false;
  }
  return allow?.models === undefined || allow.models.some((p) => selectorWithin(p, model));
}

export const profileAllowed = (allow: PolicyAllow | undefined, profile: string) =>
  allow?.profiles === undefined || allow.profiles.includes(profile);

/** Why a harness isn't allowed, in a sentence, or undefined when it is. */
export function harnessRefusal(allow: PolicyAllow | undefined, harness: string, label: string) {
  return harnessAllowed(allow, harness)
    ? undefined
    : `harness ${harness} isn't allowed by ${label} (allowed: ${(allow?.harnesses ?? []).join(", ") || "none"})`;
}

/** Why a model isn't allowed, in a sentence, or undefined when it is. */
export function modelRefusal(allow: PolicyAllow | undefined, model: string, label: string) {
  if (modelAllowed(allow, model)) return undefined;
  return `model ${model} isn't allowed by ${label} (it allows ${allowedModels(allow)})`;
}

// ─── Applying the floors to one workflow ────────────────────────────────────────────────────────

type Where = { file: string; path: ReadonlyArray<string | number> };

export type FloorInput = {
  /** The policy and its pin. */
  pin: TeamPolicyPin;
  spec: TeamPolicySpec;
  /** How messages name the policy. Default `team policy v<version>`. */
  label?: string;
  /** The workflow's file, and what compile resolved for it. */
  workflowFile: string;
  stages: readonly Stage[];
  /** A stage's path in the workflow document (`/spec/stages/<i>/…`). */
  stagePath: (index: number, ...rest: Array<string | number>) => Array<string | number>;
  artifacts: Readonly<Record<string, ArtifactDecl>>;
  workflowDefaults?: Defaults;
  factoryDefaults: Defaults;
  /** factory.yaml, for a refusal of its defaults. */
  factoryFile?: string;
  autonomy?: Autonomy;
  gates: Readonly<Record<string, GateSpec>>;
  /** Where gate `name`'s definition is: the workflow's own `spec.gates`, or its gate file. */
  gateAt: (name: string) => Where;
  approvals: Readonly<Record<string, ApprovalPolicySpec>>;
  approvalAt: (name: string) => Where;
  agents: Readonly<Record<string, AgentDefinition>>;
  profiles: Readonly<Record<string, TaskProfileSpec>>;
  profileAt: (name: string) => Where;
  /**
   * The harness registry (P2-R1 H4): the model a harness runs when no layer names one
   * (`defaultHarnessModel` in @agentrail/agent-stage, which the executor uses). Absent: a stage
   * that names no model can't be checked, so a policy that restricts models refuses it.
   */
  harnessModel?: (harness: string) => string | undefined;
};

export type FloorOutput = {
  gates: Record<string, GateSpec>;
  approvals: Record<string, ApprovalPolicySpec>;
  autonomy?: Autonomy;
  profiles: Record<string, TaskProfileSpec>;
  /**
   * When the policy restricts models or providers: the default model of each harness a stage may
   * run with (each literal one, the fallback, and every harness the policy allows), so the
   * decider checks the model a stage that names none actually runs (`RunConfig.harnessModels`).
   */
  harnessModels?: Record<string, string>;
  raises: FloorRaise[];
  refusals: FloorRefusal[];
};

/** Whether a policy restricts which models run: it lists models or providers. */
export const restrictsModels = (allow: PolicyAllow | undefined) =>
  allow?.models !== undefined || allow?.providers !== undefined;

/** What a model restriction allows, for a sentence: `providers a, b; models x`. */
export function allowedModels(allow: PolicyAllow | undefined): string {
  return [
    allow?.providers === undefined ? undefined : `providers ${allow.providers.join(", ")}`,
    allow?.models === undefined ? undefined : `models ${allow.models.join(", ")}`,
  ]
    .filter((p) => p !== undefined)
    .join("; ");
}

const pointer = (path: ReadonlyArray<string | number>) =>
  path.length === 0
    ? ""
    : `/${path.map((s) => String(s).replaceAll("~", "~0").replaceAll("/", "~1")).join("/")}`;

/** The policy names a templated approval stage may render to: its quoted literals, when known. */
function templatedPolicies(
  template: string,
  approvals: Readonly<Record<string, ApprovalPolicySpec>>,
): string[] {
  const named = [...template.matchAll(/['"]([^'"]+)['"]/g)]
    .map((m) => m[1] as string)
    .filter((n) => n in approvals);
  return named.length > 0 ? [...new Set(named)] : Object.keys(approvals);
}

const bindsOf = (policy: ApprovalPolicySpec | undefined): string[] =>
  policy === undefined ? [] : Array.isArray(policy.binds_to) ? policy.binds_to : [policy.binds_to];

/**
 * The declared artifact an input names. `<loop>.best` is a version of the artifact the loop
 * selects: its body fanout's output, or its body's output when it has no fanout. A loop that
 * could select more than one keeps `best`, which no approval binds and no stage produces.
 */
function artifactOf(stages: readonly Stage[], ref: string): string {
  const dot = ref.lastIndexOf(".");
  if (dot < 0) return ref;
  const name = ref.slice(dot + 1);
  const loop = stages.find((s) => s.kind === "loop" && s.id === ref.slice(0, dot));
  if (name !== "best" || loop?.kind !== "loop") return name;
  const fanout = loop.body.find((s) => s.kind === "fanout");
  const outputs = new Set(
    fanout?.kind === "fanout"
      ? fanout.stage.outputs
      : loop.body.flatMap((s) => (s.kind === "agent" ? s.outputs : [])),
  );
  return outputs.size === 1 ? ([...outputs][0] as string) : name;
}

/** The artifact an effect stage applies, as the decider picks it (`startEffect`). */
function appliedBy(
  stages: readonly Stage[],
  index: number,
  approvals: Readonly<Record<string, ApprovalPolicySpec>>,
): string {
  const stage = stages[index];
  if (stage?.kind === "effect" && stage.input !== undefined) return artifactOf(stages, stage.input);
  for (let i = index - 1; i >= 0; i--) {
    const s = stages[i];
    if (s?.kind !== "approval") continue;
    const names = isTemplate(s.policy) ? templatedPolicies(s.policy, approvals) : [s.policy];
    const first = bindsOf(approvals[names[0] ?? ""])[0];
    if (first !== undefined) return first;
  }
  return "change";
}

export function applyFloors(input: FloorInput): FloorOutput {
  const { pin, spec } = input;
  const v = input.label ?? `team policy v${pin.version}`;
  const raises: FloorRaise[] = [];
  const refusals: FloorRefusal[] = [];
  const gates: Record<string, GateSpec> = structuredClone({ ...input.gates });
  const approvals: Record<string, ApprovalPolicySpec> = structuredClone({ ...input.approvals });
  let autonomy = input.autonomy === undefined ? undefined : structuredClone(input.autonomy);
  const raise = (r: Omit<FloorRaise, "path" | "file"> & Where) =>
    raises.push({ ...r, file: r.file, path: pointer(r.path) });
  const refuse = (r: FloorRefusal) => refusals.push(r);
  const stage = (i: number, ...rest: Array<string | number>): Where => ({
    file: input.workflowFile,
    path: input.stagePath(i, ...rest),
  });

  // 1. Gate enforcement: raised wherever a gate of the kind appears (every use reads its spec).
  for (const floor of spec.floors?.gates ?? []) {
    for (const [name, gate] of Object.entries(gates)) {
      if (gate.kind !== floor.kind) continue;
      if (enforcementRank(gate.enforcement) >= enforcementRank(floor.enforcement)) continue;
      const where = input.gateAt(name);
      raise({
        floor: "gates.enforcement",
        file: where.file,
        path: [...where.path, "enforcement"],
        subject: name,
        from: gate.enforcement,
        to: floor.enforcement,
        message: `gate ${name} (${floor.kind}) is ${gate.enforcement}; ${v} raises every ${floor.kind} gate to ${floor.enforcement}`,
      });
      gates[name] = { ...gate, enforcement: floor.enforcement } as GateSpec;
    }
  }

  // 2. Required gate kinds: every applied git/change was checked by one first.
  const required = (spec.floors?.gates ?? []).filter((f) => f.required === true);
  if (required.length > 0) {
    const kindsOf = (names: readonly string[] | undefined) =>
      new Set((names ?? []).map((n) => gates[n]?.kind).filter((k) => k !== undefined));
    const changes = Object.entries(input.artifacts)
      .filter(([, d]) => d.type === "git/change")
      .map(([n]) => n);
    input.stages.forEach((st, i) => {
      if (st.kind !== "effect") return;
      const applied = appliedBy(input.stages, i, approvals);
      if (input.artifacts[applied]?.type !== "git/change") return;
      const before = input.stages.slice(0, i);
      const producers = before
        .map((s, j) => ({ s, j }))
        .filter(
          ({ s }) =>
            (s.kind === "agent" && s.outputs.includes(applied)) ||
            (s.kind === "fanout" && s.stage.outputs.includes(applied)),
        );
      const lastProducer = producers.at(-1)?.j ?? -1;
      for (const floor of required) {
        const byProducers =
          producers.length > 0 &&
          producers.every(({ s }) =>
            kindsOf(s.kind === "agent" ? s.gates : s.kind === "fanout" ? mergedGates(s) : []).has(
              floor.kind,
            ),
          );
        const byGateStage = before.some(
          (s, j) =>
            j > lastProducer &&
            s.kind === "gate" &&
            s.when === undefined &&
            (s.input === undefined
              ? changes.length === 1
              : artifactOf(input.stages, s.input) === applied) &&
            kindsOf(s.gates).has(floor.kind),
        );
        if (byProducers || byGateStage) continue;
        refuse({
          ...stage(i, "id"),
          code: "team_policy_required_gate",
          message: `stage ${st.id} applies ${applied}, which no ${floor.kind} gate checks first; ${v} requires one (in the stage that produces it, a gate stage with no when, or a fanout's merge gates)`,
        });
      }
    });
  }

  // 3. Approvals: exclusions and counts raised, a short quorum refused.
  const floorExclude = spec.floors?.approvals?.exclude ?? [];
  const minCount = spec.floors?.approvals?.min_count;
  for (const [name, policy] of Object.entries(approvals)) {
    const where = input.approvalAt(name);
    if (policy.exclude !== undefined) {
      const missing = floorExclude.filter((x) => !policy.exclude?.includes(x));
      if (missing.length > 0) {
        const to = [...policy.exclude, ...missing];
        raise({
          floor: "approvals.exclude",
          file: where.file,
          path: [...where.path, "exclude"],
          subject: name,
          from: policy.exclude,
          to,
          message: `approval policy ${name} excludes ${policy.exclude.join(", ") || "nobody"}; ${v} also excludes ${missing.join(", ")}`,
        });
        policy.exclude = to;
      }
    }
    if (minCount === undefined) continue;
    if (policy.quorum !== undefined) {
      const total = policy.quorum
        .filter((g) => g.when === undefined)
        .reduce((sum, g) => sum + g.count, 0);
      if (total < minCount)
        refuse({
          file: where.file,
          path: [...where.path, "quorum"],
          code: "team_policy_min_count",
          message: `approval policy ${name}'s quorum asks for ${total} approval${total === 1 ? "" : "s"} from groups that always apply; ${v} needs at least ${minCount}, and which group gives the rest isn't a choice compile can make`,
        });
      continue;
    }
    const count = policy.count ?? 1;
    if (count < minCount) {
      raise({
        floor: "approvals.min_count",
        file: where.file,
        path: [...where.path, "count"],
        subject: name,
        from: count,
        to: minCount,
        message: `approval policy ${name} asks for ${count} approval${count === 1 ? "" : "s"}; ${v} raises it to ${minCount}`,
      });
      policy.count = minCount;
    }
  }

  // 4. Effectors that need a person's approval first, bound to what they apply.
  const guarded = spec.floors?.approvals?.before_effectors ?? [];
  input.stages.forEach((st, i) => {
    if (st.kind !== "effect" || !guarded.includes(st.effector)) return;
    const applied = appliedBy(input.stages, i, approvals);
    const approved = input.stages.slice(0, i).some((s) => {
      if (s.kind !== "approval" || s.when !== undefined) return false;
      const names = isTemplate(s.policy) ? templatedPolicies(s.policy, approvals) : [s.policy];
      return names.length > 0 && names.every((n) => bindsOf(approvals[n]).includes(applied));
    });
    if (!approved)
      refuse({
        ...stage(i, "effector"),
        code: "team_policy_approval_before",
        message: `stage ${st.id} runs ${st.effector}, which ${v} lets run only after an approval of ${applied} with no when; no earlier approval stage binds to it`,
      });
  });

  // 5. Never auto-approved: tiers and listed classes taken out of the autonomy scope.
  const never = spec.floors?.never_auto;
  if (autonomy !== undefined && (never?.tiers?.length || never?.classes?.length)) {
    const before = structuredClone(autonomy);
    const tiers = autonomy.scope.tiers.filter((t) => !(never?.tiers ?? []).includes(t));
    const classes = autonomy.scope.classes?.filter((c) => !(never?.classes ?? []).includes(c));
    const changed =
      tiers.length !== autonomy.scope.tiers.length ||
      (classes !== undefined && classes.length !== autonomy.scope.classes?.length);
    if (changed) {
      autonomy = {
        ...autonomy,
        scope: { tiers, ...(classes === undefined ? {} : { classes }) },
        ...(tiers.length === 0 || classes?.length === 0 ? { mode: "approve" as const } : {}),
      };
      raise({
        floor: "never_auto",
        file: input.workflowFile,
        path: ["spec", "autonomy", "scope"],
        subject: "autonomy",
        from: before.scope,
        to: autonomy.scope,
        message: `autonomy may auto-approve ${describeScope(before.scope)}; ${v} never auto-approves ${describeNever(never)}${autonomy.mode === "approve" && before.mode !== "approve" ? ", so autonomy is off (mode: approve)" : ""}`,
      });
    }
  }

  const floor = spec.floors?.autonomy;
  if (floor && autonomy && (autonomy.mode === "shadow" || autonomy.mode === "auto")) {
    const promote = autonomy.promote_when;
    const record = (
      key: "min_runs" | "audit_sample" | "reverts_14d" | "demote_on",
      from: unknown,
      to: unknown,
    ) =>
      raise({
        floor: `autonomy.${key}`,
        file: input.workflowFile,
        path: [
          "spec",
          "autonomy",
          ...(["min_runs", "reverts_14d"].includes(key) ? ["promote_when"] : []),
          key,
        ],
        subject: "autonomy",
        from,
        to,
        message: `${v} sets autonomy ${key} to ${JSON.stringify(to)}`,
      });
    if (!promote || promote.min_runs < floor.min_runs)
      record("min_runs", promote?.min_runs, floor.min_runs);
    if (promote?.reverts_14d === undefined || promote.reverts_14d > floor.reverts_14d)
      record("reverts_14d", promote?.reverts_14d, floor.reverts_14d);
    autonomy.promote_when = {
      ...promote,
      min_runs: Math.max(promote?.min_runs ?? 0, floor.min_runs),
      reverts_14d: Math.min(promote?.reverts_14d ?? Infinity, floor.reverts_14d),
    };
    if (autonomy.audit_sample === undefined || autonomy.audit_sample < floor.audit_sample) {
      record("audit_sample", autonomy.audit_sample, floor.audit_sample);
      autonomy.audit_sample = floor.audit_sample;
    }
    const missing = floor.demote_on.filter((t) => !autonomy?.demote_on?.includes(t));
    if (missing.length) {
      const triggers = [...(autonomy.demote_on ?? []), ...missing];
      record("demote_on", autonomy.demote_on, triggers);
      autonomy.demote_on = triggers;
    }
    if (!meetsAutonomyFloors(autonomy, floor))
      refuse({
        file: input.workflowFile,
        path: ["spec", "autonomy", "promote_when", "human_agreement"],
        code: "team_policy_autonomy",
        message: `${v} requires human agreement ${floor.human_agreement.comparator}${floor.human_agreement.value}`,
      });
  }

  // 6. What the policy allows: harnesses, providers and models, named as literals.
  const allow = spec.allow;
  const refuseValue = (where: Where, why: string | undefined, what: string) => {
    if (why !== undefined)
      refuse({ ...where, code: "team_policy_not_allowed", message: `${what}: ${why}` });
  };
  const checkHarness = (where: Where, value: string | undefined, what: string) => {
    if (value !== undefined && !isTemplate(value))
      refuseValue(where, harnessRefusal(allow, value, v), what);
  };
  const checkModel = (where: Where, value: string | undefined, what: string) => {
    if (value !== undefined && !isTemplate(value))
      refuseValue(where, modelRefusal(allow, value, v), what);
  };
  if (allow !== undefined) {
    const wf = input.workflowDefaults ?? {};
    const fd = input.factoryDefaults;
    checkHarness(
      { file: input.workflowFile, path: ["spec", "defaults", "harness"] },
      wf.harness,
      "the workflow's default",
    );
    checkModel(
      { file: input.workflowFile, path: ["spec", "defaults", "model"] },
      wf.model,
      "the workflow's default",
    );
    const factory = input.factoryFile ?? input.workflowFile;
    checkHarness(
      { file: factory, path: ["spec", "defaults", "harness"] },
      fd.harness,
      "factory.yaml's default",
    );
    checkModel(
      { file: factory, path: ["spec", "defaults", "model"] },
      fd.model,
      "factory.yaml's default",
    );
    input.stages.forEach((st, i) => {
      const body =
        st.kind === "agent" ? st : st.kind === "fanout" ? { ...st.stage, id: st.id } : undefined;
      if (body === undefined) return;
      const prefix = st.kind === "fanout" ? ["stage"] : [];
      const agentName = body.agent ?? st.id;
      const agent = input.agents[agentName]?.meta;
      checkHarness(stage(i, ...prefix, "harness"), body.harness, `stage ${st.id}`);
      checkModel(stage(i, ...prefix, "model"), body.model, `stage ${st.id}`);
      const agentAt = stage(i, ...prefix, body.agent === undefined ? "id" : "agent");
      if (body.harness === undefined)
        checkHarness(agentAt, agent?.harness, `agent ${agentName} (agents/${agentName}.md)`);
      if (body.model === undefined)
        checkModel(agentAt, agent?.model, `agent ${agentName} (agents/${agentName}.md)`);
      const resolved = body.harness ?? agent?.harness ?? wf.harness ?? fd.harness;
      if (resolved === undefined)
        checkHarness(
          stage(i, "id"),
          FALLBACK_HARNESS,
          `stage ${st.id} names no harness, so it uses the default`,
        );
      // No layer names a model: the stage runs its harness's default, which must be allowed too
      // (P2-R1 H4). A templated harness is checked when the stage starts.
      const harness = resolved ?? FALLBACK_HARNESS;
      const model = body.model ?? agent?.model ?? wf.model ?? fd.model;
      if (model !== undefined || !restrictsModels(allow) || isTemplate(harness)) return;
      const fallback = input.harnessModel?.(harness);
      if (fallback === undefined)
        refuse({
          ...stage(i, "id"),
          code: "team_policy_not_allowed",
          message: `stage ${st.id} names no model, and compile doesn't know the default model of harness ${harness}: ${v} allows only ${allowedModels(allow)}, so it can't run unchecked`,
        });
      else
        checkModel(
          stage(i, "id"),
          fallback,
          `stage ${st.id} names no model, so it runs harness ${harness}'s default`,
        );
    });
    for (const [name, gate] of Object.entries(gates))
      if (gate.kind === "llm_judge") {
        const where = input.gateAt(name);
        const model = (gate as { model?: string }).model;
        // A judge that names no model picks any the judge catalog has (P2-R1 H4).
        if (model === undefined && restrictsModels(allow))
          refuse({
            ...where,
            code: "team_policy_not_allowed",
            message: `gate ${name} names no model, so its judge may use any model the judge catalog has; ${v} allows only ${allowedModels(allow)}`,
          });
        else
          checkModel({ file: where.file, path: [...where.path, "model"] }, model, `gate ${name}`);
      }
  }
  const harnessModels = restrictsModels(allow) ? defaultsOf(input) : undefined;

  // 7. Task profiles: the allowed ones only; one named as a literal outside them is refused.
  const profiles: Record<string, TaskProfileSpec> = {};
  for (const [name, p] of Object.entries(input.profiles)) {
    if (profileAllowed(allow, name)) {
      profiles[name] = p;
      continue;
    }
    const where = input.profileAt(name);
    raise({
      floor: "allow.profiles",
      file: where.file,
      path: where.path,
      subject: name,
      from: name,
      to: null,
      message: `task profile ${name} isn't allowed by ${v} (allowed: ${(allow?.profiles ?? []).join(", ") || "none"}), so no run on this coordinator is given it`,
    });
  }
  if (allow?.profiles !== undefined)
    input.stages.forEach((st, i) => {
      const body =
        st.kind === "agent" ? st : st.kind === "fanout" ? { ...st.stage, id: st.id } : undefined;
      if (body === undefined) return;
      const prefix = st.kind === "fanout" ? ["stage"] : [];
      const agentName = body.agent ?? st.id;
      const named = body.profile ?? input.agents[agentName]?.meta.profile;
      if (named === undefined || isTemplate(named) || profileAllowed(allow, named)) return;
      refuse({
        ...stage(i, ...prefix, body.profile === undefined ? "id" : "profile"),
        code: "team_policy_not_allowed",
        message: `${body.profile === undefined ? `agent ${agentName}'s` : `stage ${st.id}'s`} task profile ${named} isn't allowed by ${v} (allowed: ${allow.profiles?.join(", ") || "none"})`,
      });
    });

  return {
    gates,
    approvals,
    ...(autonomy === undefined ? {} : { autonomy }),
    profiles,
    ...(harnessModels === undefined || Object.keys(harnessModels).length === 0
      ? {}
      : { harnessModels }),
    raises,
    refusals,
  };
}

/**
 * The default model of each harness a stage of the workflow may run with, by the registry: every
 * literal harness a stage resolves to, the fallback, and every harness the policy allows (a
 * templated harness must be one of them when the policy lists them).
 */
function defaultsOf(input: FloorInput): Record<string, string> {
  const named = new Set<string>(input.spec.allow?.harnesses ?? []);
  const wf = input.workflowDefaults ?? {};
  for (const st of input.stages) {
    const body = st.kind === "agent" ? st : st.kind === "fanout" ? st.stage : undefined;
    if (body === undefined) continue;
    const agent = input.agents[body.agent ?? st.id]?.meta;
    const harness = body.harness ?? agent?.harness ?? wf.harness ?? input.factoryDefaults.harness;
    named.add(harness === undefined || isTemplate(harness) ? FALLBACK_HARNESS : harness);
  }
  const out: Record<string, string> = {};
  for (const harness of [...named].sort()) {
    const model = input.harnessModel?.(harness);
    if (model !== undefined) out[harness] = model;
  }
  return out;
}

function describeScope(scope: Autonomy["scope"]) {
  return `${scope.tiers.join(", ") || "no"} tier${scope.tiers.length === 1 ? "" : "s"}${scope.classes === undefined ? "" : ` in class${scope.classes.length === 1 ? "" : "es"} ${scope.classes.join(", ") || "none"}`}`;
}

function describeNever(never: NeverAuto | undefined) {
  const parts = [
    never?.tiers?.length
      ? `tier${never.tiers.length === 1 ? "" : "s"} ${never.tiers.join(", ")}`
      : undefined,
    never?.classes?.length
      ? `class${never.classes.length === 1 ? "" : "es"} ${never.classes.join(", ")}`
      : undefined,
  ].filter((p) => p !== undefined);
  return parts.join(" or ");
}
