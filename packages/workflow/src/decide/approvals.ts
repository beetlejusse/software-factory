import type {
  ApprovalChannel,
  Decision as ApprovalDecision,
  ApprovalPolicySpec,
  ApprovalRequirements,
  ApprovalStage,
  Binding,
  DiffLineComment,
  DirectoryAuthentication,
  Exclusion,
  Principal,
  RunActionRequest,
} from "@agentrail/contracts";
import { parseDiffLineComments, validateRef } from "@agentrail/contracts";
import { parseGlobs } from "@agentrail/gates";
import { isTemplate, renderTemplate, UNKNOWN_CHANGE } from "../cel.ts";
import type { ApprovalOpened, ApprovalState } from "../contract.ts";
import { loopOutput } from "../loop.ts";
import {
  type ApprovalRecord,
  type ArtifactRecord,
  currentChange,
  dismissedPredecessor,
  feedbackText,
  type LineComment,
} from "../state.ts";
import { contributorsOf, ownerOf, parties, rolesOf, sameParty } from "./access.ts";
import { retryAgent } from "./agent-attempt.ts";
import { stageCompleted } from "./artifacts.ts";
import type { RunCommand } from "./commands.ts";
import {
  changeStats,
  type DecisionContext,
  emit,
  iso,
  MIN_REASON,
  refuse,
  sameAccount,
  sameBindings,
  samePrincipal,
  sameStage,
  scope,
  stageDef,
  stages,
  waitMs,
} from "./context.ts";
import { passCleared } from "./gates.ts";
import { assignSeats } from "./quorum.ts";
import { enter } from "./stages.ts";
import { block, setTimer, status, wait } from "./status.ts";

/**
 * The git changes an approval binds, as the run's versions record them by hash (P2-R1 H3): the
 * exact versions it ties to, whichever is the run's newest change.
 */
function boundChanges(m: DecisionContext, bindsTo: readonly Binding[]): ArtifactRecord[] {
  return bindsTo.flatMap((b) => {
    const v = m.s.versions.find((a) => a.hash === b.hash && a.type === "git/change");
    return v === undefined ? [] : [v];
  });
}

/**
 * Why the pinned team policy never lets this approval be automatic, or undefined:
 *
 * - `floors.never_auto`: the run's tier and class, and the paths each git change the approval
 *   binds touches, read by hash (P2-R1 H3). A bound change whose paths couldn't be read is treated
 *   as touching them, and so is every change when a listed pattern can't be parsed (P2-R1 M8): a
 *   restriction that can't be applied is never taken as no restriction.
 * - `floors.approvals.before_effectors` (P2-R1 H2): a guarded effector later in the workflow
 *   applies what this approval binds, so a person approves it. An effect stage that names no
 *   input applies the latest approval's first binding, so it counts too.
 */
function neverAuto(
  m: DecisionContext,
  bindsTo: readonly Binding[],
  stageId: string,
): string | undefined {
  if (m.s.risk?.tier === "high" || !m.s.risk || !m.s.workClass || m.s.workClass === "unclassified")
    return "high-risk or unclassified work";
  if (contributorsOf(m.s).length) return "a human contributed to this run";
  const label = `team policy v${m.config.teamPolicy?.version ?? 0}`;
  const guard = personFirst(m, bindsTo, stageId);
  if (guard !== undefined)
    return `${label} lets ${guard.effector} run only after a person approves ${guard.name}`;
  const never = m.config.policy?.floors?.never_auto;
  if (never === undefined) return undefined;
  const tier = m.s.risk?.tier;
  if (tier !== undefined && never.tiers?.includes(tier))
    return `${label} never auto-approves ${tier}-risk work`;
  const cls = m.s.workClass;
  if (cls !== undefined && never.classes?.includes(cls))
    return `${label} never auto-approves work of class ${cls}`;
  if (never.paths === undefined || never.paths.length === 0) return undefined;
  const changes = boundChanges(m, bindsTo);
  if (changes.length === 0) return undefined;
  const { globs, invalid } = parseGlobs(never.paths);
  if (invalid.length > 0)
    return `${label} never auto-approves a change touching ${never.paths.join(", ")}, and its pattern ${invalid[0]?.pattern} can't be read`.slice(
      0,
      400,
    );
  for (const change of changes) {
    const stats = changeStats(m.s, m.deps, change.hash, m.reread);
    if (stats === undefined || stats === UNKNOWN_CHANGE)
      return `${label} never auto-approves a change touching ${never.paths.join(", ")}, and the paths of ${change.name} (${change.hash.slice(0, 19)}) couldn't be read`.slice(
        0,
        400,
      );
    const hit = stats.paths.find((path) => globs.some((g) => g.matches(path)));
    if (hit !== undefined) return `${label} never auto-approves a change touching ${hit}`;
  }
  return undefined;
}

/**
 * The first effector the pinned team policy wants a person's approval before
 * (`floors.approvals.before_effectors`) that a later effect stage runs on one of `bindsTo`'s
 * artifacts, with that artifact's name; undefined when none does (P2-R1 H2).
 */
function personFirst(
  m: DecisionContext,
  bindsTo: readonly Binding[],
  stageId: string,
): { effector: string; name: string } | undefined {
  const guarded = m.config.policy?.floors?.approvals?.before_effectors ?? [];
  if (guarded.length === 0) return undefined;
  const list = stages(m);
  const from = list.findIndex((s) => s.id === stageId);
  for (const st of list.slice(from + 1)) {
    if (st.kind !== "effect" || !guarded.includes(st.effector)) continue;
    // By the artifact the input resolves to, as `startEffect` looks it up: `search.best` is a
    // version of `change`.
    const name =
      st.input === undefined ? bindsTo[0]?.name : (loopOutput(m.s, st.input)?.name ?? st.input);
    if (name !== undefined && bindsTo.some((b) => b.name === name))
      return { effector: st.effector, name };
  }
  return undefined;
}

/**
 * The latest satisfied approval bound to `name` at `hash`. `byPerson`: only one a person gave,
 * not earned autonomy (`approval.auto_approved`), as a guarded effector needs (P2-R1 H2).
 */
export function satisfiedFor(
  m: DecisionContext,
  name: string,
  hash: string,
  byPerson = false,
): ApprovalRecord | undefined {
  return Object.values(m.s.approvals)
    .filter(
      (a) =>
        a.status === "satisfied" &&
        independentApproval(m, a) &&
        !(byPerson && a.auto === true) &&
        a.bindsTo.some((b) => b.name === name && b.hash === hash),
    )
    .at(-1);
}

/** A recorded quorum loses its authority when any counted reviewer becomes a contributor. */
export function independentApproval(m: DecisionContext, a: ApprovalRecord) {
  const contributors = contributorsOf(m.s);
  if (!contributors.length) return true;
  if (a.auto) return false;
  const eligible: Principal[] = [];
  for (const d of a.decisions) {
    const proof =
      d.githubLogin !== undefined ? ({ kind: "github", login: d.githubLogin } as const) : undefined;
    if (
      (d.decision === "approve" || d.decision === "edit") &&
      !excludedReviewer(m, a, d.actor, proof) &&
      (!m.directory || m.directory.can(d.actor, "approvals.decide")) &&
      !eligible.some((x) => samePrincipal(x, d.actor))
    )
      eligible.push(d.actor);
  }
  const seats = assignSeats(
    a.quorum.map((q) => ({ ...q, eligible: q.eligible ?? [] })),
    eligible,
    m.directory,
  );
  return seats.total > 0 && seats.filled === seats.total;
}

export function reopenForIndependence(m: DecisionContext, a: ApprovalRecord, effectStage: string) {
  emit(m, "approval.independence_lost", {
    runId: m.s.runId,
    approvalId: a.approvalId,
    effectStage,
  });
  restartApproval(m, a);
}

/** Retire the entire round atomically. The forge bridge replays surviving votes. */
export function dismissReview(m: DecisionContext, approvalId: string, reviewId: number) {
  const { current, approvals } = m.s;
  if (current.kind !== "approval" || current.approvalId !== approvalId) return;
  const a = approvals[approvalId];
  if (
    a?.status !== "open" ||
    !a.decisions.some(
      (d) =>
        d.decision === "approve" &&
        d.channel === "github_review" &&
        (d.githubReviewId === undefined || d.githubReviewId === reviewId),
    )
  )
    return;
  reopenForReview(m, a, `GitHub review ${reviewId} was dismissed.`);
}

/** At submission the approval stage already succeeded. Cancel the refused merge instead. */
export function reopenForReview(m: DecisionContext, a: ApprovalRecord, message: string) {
  const { current, runId } = m.s;
  const { approvalId } = a;
  const stale = a.bindsTo[0];
  if (!stale || (current.kind !== "approval" && current.kind !== "effect")) return;
  emit(m, "approval.invalidated", {
    runId,
    approvalId,
    cause: "approver_ineligible",
    stale,
    currentHash: stale.hash,
  });
  for (const t of Object.values(m.s.timers))
    if (t.open && t.approvalId === approvalId)
      emit(m, "timer.canceled", { timerId: t.timerId, reason: "approval_closed" });
  stageCompleted(m, current.stage, "canceled", undefined, {
    code: current.kind === "effect" ? "review_quorum_lost" : "review_dismissed",
    message,
  });
  restartApproval(m, a);
}

export function restartApproval(m: DecisionContext, a: ApprovalRecord) {
  const stage = { ...a.stage, attempt: (m.s.attempts[a.stage.id] ?? a.stage.attempt) + 1 };
  status(m, "running", { reason: "stage_started", stage });
  emit(m, "stage.started", { runId: m.s.runId, kind: "approval", stage });
}

function policyName(m: DecisionContext, stage: ApprovalStage): string | undefined {
  if (!isTemplate(stage.policy)) return stage.policy;
  const r = renderTemplate(stage.policy, scope(m));
  return r.ok && typeof r.value === "string" ? r.value : undefined;
}

export function openApproval(
  m: DecisionContext,
  cmd: Extract<RunCommand, { type: "open_approval" }>,
) {
  const cur = m.s.current;
  if (cur.kind !== "approval" || cur.approvalId !== undefined || !sameStage(cur.stage, cmd.stage))
    return;
  const stage = stageDef(m, cmd.stage.id);
  if (stage?.kind !== "approval") return;
  const fallback =
    m.s.approvalRecheck?.approvalStage === stage.id ? m.s.approvalRecheck.fenced : undefined;
  const revoked = fallback && m.s.approvals[fallback.revokedApprovalId];
  const name = revoked?.policy ?? policyName(m, stage);
  const policy = name === undefined ? undefined : m.config.approvals[name];
  if (name === undefined || policy === undefined)
    return block(
      m,
      "policy_denied",
      `Stage ${stage.id}'s approval policy ${stage.policy} didn't resolve.`,
      { stage: cmd.stage },
    );
  const bindsTo: Binding[] = revoked ? [...revoked.bindsTo] : [];
  if (!revoked)
    for (const b of Array.isArray(policy.binds_to) ? policy.binds_to : [policy.binds_to]) {
      const a = m.s.artifacts[b];
      if (!a)
        return block(
          m,
          "policy_denied",
          `Approval ${name} binds to ${b}, which no stage has produced.`,
          { stage: cmd.stage },
        );
      bindsTo.push({ name: b, hash: a.hash });
    }
  const refresh = dismissedPredecessor(m.s, cmd.stage);
  const approvalId =
    (!refresh && fallback ? fallback.humanApprovalId : undefined) ??
    `${m.s.runId}:${stage.id}${cmd.stage.iteration ? ".i" + cmd.stage.iteration : ""}:${cmd.stage.attempt}:approval`;
  const autonomy = m.config.definition.spec.autonomy;
  const authority =
    !fallback &&
    !refresh &&
    cmd.authority &&
    validateRef("events.schema.json#/$defs/DecisionAuthoritySnapshot", cmd.authority).ok
      ? cmd.authority
      : undefined;
  const opened = m.approvals.open({
    ...(authority && { authority }),
    runId: m.s.runId,
    stage: cmd.stage,
    approvalId,
    policyName: name,
    policy,
    bindsTo,
    parties: parties(m),
    // Earned autonomy, with the work as it stands: the risk tier and the triage agent's class.
    ...(autonomy?.mode === undefined
      ? {}
      : {
          autonomy: {
            mode: autonomy.mode,
            ...(autonomy.scope ? { scope: autonomy.scope } : {}),
            work: {
              ...(m.s.risk ? { risk: m.s.risk.tier } : {}),
              ...(m.s.workClass === undefined ? {} : { class: m.s.workClass }),
            },
          },
        }),
    resolverInputs: { ...cmd.resolver, ...rolesOf(m), owner: ownerOf(m) },
    now: m.now,
  });
  if (!opened.ok)
    return block(m, "policy_denied", `Approval ${name}: ${opened.error.message}`, {
      stage: cmd.stage,
    });
  const o = opened.value;
  const contributors = contributorsOf(m.s);
  const quorum = o.quorum
    .filter((q) => q.required >= 1)
    .map((q) => ({
      ...q,
      eligible: q.eligible.filter((x) => !contributors.some((c) => sameParty(m, c, x))),
    }));
  if (quorum.some((q) => q.eligible.length < q.required))
    return block(m, "policy_denied", "Too few independent reviewers remain.", { stage: cmd.stage });
  if (quorum.length === 0)
    return block(m, "policy_denied", `Approval ${name} has no quorum.`, { stage: cmd.stage });
  const mode =
    !authority || !autonomy?.mode || autonomy.mode === "approve"
      ? "approve"
      : authority.mode === "auto"
        ? autonomy.mode
        : authority.mode;
  const veto = authority
    ? (neverAuto(m, bindsTo, stage.id) ??
      (!passesClearedForAuto(m, bindsTo) ? "uncleared gate pass" : undefined) ??
      (!advisoryClean(m, bindsTo) ? "advisory finding" : undefined))
    : undefined;
  const permitted =
    (o as PolicyOpened & { wouldAutoApprove?: boolean }).wouldAutoApprove ?? o.autoApprove;
  const vetoes = authority
    ? [
        ...authority.shadowPrediction.vetoes,
        ...(veto ? [veto] : []),
        ...(!permitted ? ["approval policy"] : []),
        ...(!cmd.autoDispatchAvailable ? ["automatic dispatch unavailable"] : []),
      ]
    : [];
  const snapshot = authority && {
    ...authority,
    shadowPrediction: {
      wouldAutoApprove: authority.shadowPrediction.wouldAutoApprove && !vetoes.length,
      vetoes: [...new Set(vetoes)],
    },
  };
  emit(m, "approval.requested", {
    runId: m.s.runId,
    stage: cmd.stage,
    approvalId,
    policy: name,
    bindsTo,
    quorum: quorum.map((q) => ({ group: q.group, required: q.required, eligible: q.eligible })),
    excluded: [
      ...o.excluded,
      ...contributorsOf(m.s).filter((c) => !o.excluded.some((x) => sameParty(m, c, x))),
    ],
    ...(o.expiresAt === undefined ? {} : { expiresAt: iso(o.expiresAt) }),
    ...(autonomy?.mode && { autonomyMode: mode }),
    ...(snapshot && { authority: snapshot }),
    ...(fallback && { reopensFencedApprovalId: fallback.revokedApprovalId }),
  });
  o.timers.forEach((t, i) => {
    setTimer(m, `${approvalId}:${t.purpose}:${i + 1}`, t.purpose, t.due, {
      approvalId,
      stage: cmd.stage,
    });
  });
  const approval = m.s.approvals[approvalId] as ApprovalRecord;
  if (
    o.autoApprove &&
    m.s.auditSample &&
    autonomy?.mode === "auto" &&
    snapshot?.mode === "auto" &&
    snapshot.shadowPrediction.wouldAutoApprove
  ) {
    emit(m, "approval.auto_approved", {
      runId: m.s.runId,
      stage: cmd.stage,
      approvalId,
      policy: name,
      bindsTo,
      sampledForAudit: m.s.auditSample.sampledForAudit,
      authority: snapshot,
    });
    return closeApproval(m, approval, "satisfied");
  }
  const owner = quorum[0]?.eligible[0] ?? ownerOf(m);
  const hasExpiry = o.timers.some((t) => t.purpose === "approval_expiry");
  wait(
    m,
    "awaiting_approval",
    owner,
    {
      reason: "approval_requested",
      detail: `Waiting for ${name} on ${bindsTo.map((b) => b.name).join(", ")}.`.slice(0, 500),
      stage: cmd.stage,
    },
    !hasExpiry,
    o.expiresAt ?? m.now + waitMs(m),
  );
}

function checkedChanges(m: DecisionContext, bindsTo: readonly Binding[]) {
  const bound = boundChanges(m, bindsTo);
  const current = currentChange(m.s);
  return bound.length > 0 ? bound : current ? [current] : [];
}

function passesClearedForAuto(m: DecisionContext, bindsTo: readonly Binding[]) {
  return checkedChanges(m, bindsTo).every((change) => {
    const pass = Object.values(m.s.passes)
      .filter((p) => p.artifactHash === change.hash)
      .at(-1);
    return !pass || passCleared(m, pass);
  });
}

/**
 * An advisory finding on a change the approval binds (the run's current change when it binds
 * none) sends an auto-approval to a person (§2.2). Each bound change is read by hash (P2-R1 H3).
 */
function advisoryClean(m: DecisionContext, bindsTo: readonly Binding[]) {
  return checkedChanges(m, bindsTo).every((change) => {
    const pass = Object.values(m.s.passes)
      .filter((p) => p.artifactHash === change.hash)
      .at(-1);
    return (
      !pass ||
      Object.values(pass.results).every((r) => r.enforcement !== "advisory" || r.result === "pass")
    );
  });
}

export function closeApproval(
  m: DecisionContext,
  a: ApprovalRecord,
  closed: "satisfied" | "changes_requested" | "rejected",
  comment?: string,
) {
  for (const t of Object.values(m.s.timers))
    if (t.open && t.approvalId === a.approvalId)
      emit(m, "timer.canceled", { timerId: t.timerId, reason: "approval_closed" });
  if (closed === "satisfied") {
    emit(m, "approval.satisfied", {
      runId: m.s.runId,
      approvalId: a.approvalId,
      bindsTo: a.bindsTo,
    });
    stageCompleted(m, a.stage, "succeeded");
    status(m, "approved", { reason: "approved", stage: a.stage });
    const pending = m.s.approvalRecheck;
    if (pending?.approvalStage === a.stage.id) {
      const target = stageDef(m, pending.effectStage);
      if (target?.kind === "effect") {
        enter(m, target);
        return;
      }
    }
    m.advance(m, a.stage.id);
    return;
  }
  stageCompleted(m, a.stage, "failed", undefined, {
    code: closed,
    message: closed === "rejected" ? "The approval was rejected." : "Changes were requested.",
  });
  if (closed === "rejected") {
    status(m, "rejected", {
      reason: "rejected",
      detail: (comment ?? "Rejected.").slice(0, 500),
      stage: a.stage,
    });
    return;
  }
  const producer = m.s.artifacts[a.bindsTo[0]?.name ?? ""]?.stage.id;
  const target = producer === undefined ? undefined : stageDef(m, producer);
  if (target?.kind !== "agent")
    return block(
      m,
      "policy_denied",
      "Changes were requested, but no agent stage produced what the approval binds to.",
      { stage: a.stage },
    );
  retryAgent(m, target, "changes_requested");
}

const DEFAULT_EXCLUDE: Exclusion[] = ["requester", "run_initiator", "agent", "last_pusher"];

const DEFAULT_DECISIONS: ApprovalDecision[] = ["approve", "request_changes", "reject"];

/** `ApprovalOpened` with the pinned policy's rules `approval.requested` has no fields for. */
type PolicyOpened = ApprovalOpened & {
  exclude?: Exclusion[];
  decisions?: ApprovalDecision[];
  channels?: ApprovalChannel[];
  order?: "any" | "sequential";
  require?: ApprovalRequirements;
};

/**
 * An open approval as its policy implementation decides it: the quorum, exclusions and expiry
 * that `approval.requested` (and any escalation) recorded, and the pinned policy's rules that
 * event can't carry: exclusions, offered decisions, channels, quorum order and requirements.
 * Rebuilt from the run's pinned configuration for every decision (and its preview), so a decision
 * after a restart is checked exactly like one before it.
 */
function openedOf(approval: ApprovalRecord, policy: ApprovalPolicySpec | undefined): PolicyOpened {
  const opened: PolicyOpened = {
    quorum: approval.quorum.map((q) => ({
      group: q.group,
      required: q.required,
      eligible: q.eligible ?? [],
    })),
    excluded: approval.excluded,
    ...(approval.expiresAt === undefined ? {} : { expiresAt: Date.parse(approval.expiresAt) }),
    timers: [],
  };
  if (!policy) return opened;
  opened.exclude = [...(policy.exclude ?? DEFAULT_EXCLUDE)];
  opened.decisions = [...(policy.decisions ?? DEFAULT_DECISIONS)];
  opened.order = policy.order ?? "any";
  if (policy.channels) opened.channels = [...policy.channels];
  if (policy.require) opened.require = { ...policy.require };
  return opened;
}

const REFUSAL: Record<string, string> = {
  not_eligible: "not_eligible",
  excluded: "separation_of_duties",
  stale_binding: "stale_binding",
  already_decided: "already_decided",
  not_open: "already_decided",
  comment_required: "reason_required",
};

/** Inline diff comments converted to `approval.decided` line comments with file/range context. */
function diffLineComments(
  m: DecisionContext,
  bindsTo: readonly Binding[],
  given: readonly DiffLineComment[] | undefined,
): LineComment[] {
  if (!given?.length) return [];
  const parsed = parseDiffLineComments(given);
  if (parsed === undefined) {
    refuse("invalid_decision", "Invalid inline diff comments.");
    return [];
  }
  const activeHash = currentChange(m.s)?.hash;
  for (const c of parsed) {
    if (
      c.artifactHash !== undefined &&
      c.artifactHash !== activeHash &&
      !bindsTo.some((b) => b.hash === c.artifactHash)
    ) {
      refuse(
        "stale_binding",
        "An inline diff comment references a change that is no longer current.",
      );
      return [];
    }
  }
  return parsed.map((c) => {
    const range = c.endLine === undefined ? `${c.line}` : `${c.line}-${c.endLine}`;
    const side = c.side === "old" ? " (removed)" : "";
    return {
      text: c.body,
      line: c.line,
      quote: `File: ${c.path}:${range}${side}`.slice(0, 500),
    };
  });
}

/** Line comments as `approval.decided` carries them: trimmed, within the catalog's limits. */
function lineComments(given: readonly LineComment[] | undefined): LineComment[] {
  const out: LineComment[] = [];
  for (const c of given ?? []) {
    const text = typeof c?.text === "string" ? c.text.trim() : "";
    if (text === "") continue;
    if (text.length > 4000)
      refuse("invalid_decision", "A line comment is at most 4000 characters.");
    if (c.line !== undefined && !(Number.isSafeInteger(c.line) && c.line >= 1))
      refuse("invalid_decision", "A line comment's line is a positive whole number.");
    const quote = typeof c.quote === "string" ? c.quote.trim().slice(0, 500) : "";
    out.push({
      text,
      ...(c.line === undefined ? {} : { line: c.line }),
      ...(quote === "" ? {} : { quote }),
    });
  }
  if (out.length > 200) refuse("invalid_decision", "A decision carries at most 200 line comments.");
  return out;
}

export function excludedReviewer(
  m: DecisionContext,
  a: ApprovalRecord,
  actor: Principal,
  proof?: DirectoryAuthentication,
): boolean {
  const p = parties(m);
  const declared = m.config.approvals[a.policy]?.exclude ?? DEFAULT_EXCLUDE;
  const check = (candidate: Principal) =>
    p.contributors.some((x) => sameParty(m, x, candidate)) ||
    a.excluded.some((x) => sameParty(m, x, candidate)) ||
    sameParty(m, candidate, p.agent) ||
    (declared.includes("requester") && sameParty(m, candidate, p.requester)) ||
    (declared.includes("run_initiator") && sameParty(m, candidate, p.initiator)) ||
    ((declared.includes("last_pusher") ||
      a.bindsTo.some((b) => m.s.artifacts[b.name]?.type === "git/change")) &&
      sameParty(m, candidate, p.lastPusher));
  if (check(actor)) return true;
  if (proof?.kind === "github") return check({ kind: "user", id: proof.login });
  return false;
}

export function decideApproval(
  m: DecisionContext,
  action: Extract<RunActionRequest, { kind: "decide" }>,
  actor: Principal,
  via: ApprovalChannel = "web",
  collect = false,
  proof?: DirectoryAuthentication,
) {
  const a = m.s.approvals[action.approvalId];
  if (!a) refuse("not_applicable", `This run has no approval ${action.approvalId}.`);
  const approval = a as ApprovalRecord;
  if (
    m.s.current.kind !== "approval" ||
    m.s.current.approvalId !== approval.approvalId ||
    (approval.status !== "open" && !(collect && approval.status === "changes_requested"))
  )
    refuse("already_decided", `Approval ${approval.approvalId} is ${approval.status}.`);
  if (!collect && approval.guidance?.length)
    refuse("not_applicable", "Review guidance is waiting for the agent.");
  const current = approval.bindsTo.every((b) => m.s.artifacts[b.name]?.hash === b.hash);
  if (!sameBindings(action.bindsTo, approval.bindsTo) || !current)
    refuse(
      "stale_binding",
      "What you reviewed is no longer the current version: reload and look again.",
    );
  const policy = m.config.approvals[approval.policy];
  const comment = action.comment?.trim() ?? "";
  const comments = lineComments([
    ...(action.comments ?? []),
    ...diffLineComments(m, approval.bindsTo, action.diffComments),
  ]);
  // What the policy and the agent read: the comment, then each line comment.
  const said = feedbackText(comment, comments, via);
  if ((action.decision === "request_changes" || action.decision === "reject") && said === "")
    refuse("reason_required", "Requesting changes or rejecting needs a comment.");
  if (action.decision === "reject" && said.length < MIN_REASON)
    refuse(
      "reason_required",
      `A rejection needs a written reason of at least ${MIN_REASON} characters.`,
    );
  // The pinned policy's own rules are a floor too, whatever the policy implementation does.
  if (policy?.channels && !policy.channels.includes(via))
    refuse("invalid_decision", `Approval ${approval.policy} isn't decided through ${via}.`);
  if (!(policy?.decisions ?? DEFAULT_DECISIONS).includes(action.decision))
    refuse("invalid_decision", `Approval ${approval.policy} doesn't offer ${action.decision}.`);
  if (policy?.require?.reason && said === "")
    refuse("reason_required", `Approval ${approval.policy} needs a written reason.`);
  const p = parties(m);
  // The requester may withdraw their own request (reject) even where separation of duties keeps
  // them from approving: a rejection can't satisfy anything. @agentrail/approvals has the same rule.
  // In team mode the requester is exactly the principal recorded on the run, never an alias.
  const withdrawing =
    action.decision === "reject" &&
    (m.directory ? samePrincipal(actor, p.requester) : sameAccount(actor, p.requester));
  // The workflow's own exclusions are a floor, whatever the policy implementation returned. The
  // agent (the factory's own forge account, under any kind) is always excluded.
  if (!withdrawing && excludedReviewer(m, approval, actor, proof))
    refuse("separation_of_duties", "Separation of duties: you can't decide this approval.");
  // While a quorum is still open, a reviewer can replace their GitHub vote on the same
  // head. Keep both events in the audit log and evaluate their new request against the
  // other votes. A repeated approval must still go through the normal duplicate guard.
  const prior = collect
    ? approval.decisions.filter(
        (d) => d.channel !== "github_review" || !sameAccount(d.actor, actor),
      )
    : approval.decisions;
  const state: ApprovalState = {
    approvalId: approval.approvalId,
    bindsTo: approval.bindsTo,
    opened: openedOf(approval, policy),
    decisions: prior
      .filter(
        (d) =>
          !p.contributors.some(
            (c) =>
              sameParty(m, c, d.actor) ||
              (d.githubLogin !== undefined && sameParty(m, c, { kind: "user", id: d.githubLogin })),
          ),
      )
      .map((d) => ({
        actor: d.actor,
        decision: d.decision,
        channel: d.channel,
        ...(d.group === undefined ? {} : { group: d.group }),
        ...(d.comment === undefined ? {} : { comment: d.comment }),
        at: Date.parse(d.at),
      })),
    status: "open",
  };
  const channel: ApprovalChannel = via;
  const verdict = m.approvals.decide(
    state,
    {
      approvalId: approval.approvalId,
      actor,
      decision: action.decision,
      channel,
      ...(proof === undefined ? {} : { authenticatedBy: proof }),
      bindsTo: action.bindsTo,
      ...(said === "" ? {} : { comment: said }),
      at: m.now,
    },
    p,
  );
  if (!verdict.accepted) refuse(REFUSAL[verdict.code] ?? "not_eligible", verdict.message);
  const accepted = verdict as Extract<typeof verdict, { accepted: true }>;
  const group = accepted.state.decisions.at(-1)?.group;
  const emittedComment =
    comment !== ""
      ? comment
      : comments.length > 0 &&
          (action.decision === "request_changes" || action.decision === "reject")
        ? `See ${comments.length} inline comment${comments.length === 1 ? "" : "s"}.`
        : "";
  emit(m, "approval.decided", {
    runId: m.s.runId,
    approvalId: approval.approvalId,
    decision: action.decision,
    bindsTo: approval.bindsTo,
    ...(group === undefined ? {} : { group }),
    channel,
    ...(emittedComment === "" ? {} : { comment: emittedComment }),
    ...(comments.length === 0 ? {} : { comments }),
  });
  if (
    accepted.closed === "satisfied" &&
    !independentApproval(m, m.s.approvals[approval.approvalId] ?? approval)
  )
    return;
  if (accepted.closed && !collect)
    closeApproval(m, m.s.approvals[approval.approvalId] as ApprovalRecord, accepted.closed, said);
}

/**
 * Who an escalation goes to: the pinned policy's `timeout.escalate_to`, resolved by the policy
 * implementation with the same exclusions, never the factory's own account. Undefined (the
 * current roster is reminded instead) when the policy names nobody, the implementation can't
 * resolve it, or it resolves to nobody who may decide. In team mode the exclusions compare
 * people (`samePerson`), and only someone who may decide approvals now is added.
 */
export function escalationTargets(m: DecisionContext, a: ApprovalRecord): Principal[] | undefined {
  const policy = m.config.approvals[a.policy];
  if (!policy?.timeout?.escalate_to || !m.approvals.escalation) return undefined;
  const change = currentChange(m.s);
  const stats = change ? changeStats(m.s, m.deps, change.hash) : undefined;
  const p = parties(m);
  const resolved = m.approvals.escalation({
    runId: m.s.runId,
    stage: a.stage,
    approvalId: a.approvalId,
    policyName: a.policy,
    policy,
    bindsTo: a.bindsTo,
    parties: p,
    resolverInputs: {
      owner: ownerOf(m),
      ...rolesOf(m),
      ...(stats && stats !== UNKNOWN_CHANGE ? { changedPaths: stats.paths } : {}),
    },
    now: m.now,
  });
  if (!resolved.ok) return undefined;
  const to = resolved.value.filter(
    (x) =>
      x.kind === "user" &&
      !a.excluded.some((e) => sameParty(m, e, x)) &&
      !p.contributors.some((c) => sameParty(m, c, x)) &&
      !sameParty(m, x, p.agent) &&
      !sameParty(m, x, p.lastPusher) &&
      (!m.directory || m.directory.can(x, "approvals.decide")),
  );
  return to.length > 0 ? to : undefined;
}
