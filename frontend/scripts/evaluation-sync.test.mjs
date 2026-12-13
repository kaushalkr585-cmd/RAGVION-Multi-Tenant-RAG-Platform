import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import ts from "typescript";

const syncSource = await readFile(new URL("../src/lib/evaluationSync.ts", import.meta.url), "utf8");
const compiled = ts.transpileModule(syncSource, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText;
const syncMod = await import(
  `data:text/javascript;base64,${Buffer.from(compiled).toString("base64")}`
);

const {
  normalizeEvaluationCounters,
  normalizeStrategyProgress,
  shouldAcceptEvaluationSnapshot,
  reconcileEvaluationSnapshot,
} = syncMod;

test("2/80 completed displays exactly 2.5% and running cases never raise completion percentage", () => {
  const snap = normalizeEvaluationCounters({
    total_test_samples: 20,
    progress: {
      total_cases: 80,
      completed_cases: 2,
      running_cases: 2,
      pending_cases: 76,
      failed_cases: 0,
      cancelled_cases: 0,
      skipped_cases: 0,
    },
  });
  assert.equal(snap.completedCases, 2);
  assert.equal(snap.runningCases, 2);
  assert.equal(snap.pendingCases, 76);
  assert.equal(snap.progressPercentage, 2.5);
  assert.equal(
    snap.completedCases +
      snap.runningCases +
      snap.pendingCases +
      snap.failedCases +
      snap.cancelledCases +
      snap.skippedCases,
    snap.totalCases
  );

  // Even if 10 cases are running at 0 completed, progress stays 0%
  const zeroDone = normalizeEvaluationCounters({
    total_test_samples: 20,
    progress: { total_cases: 80, completed_cases: 0, running_cases: 10 },
  });
  assert.equal(zeroDone.progressPercentage, 0);
});

test("strategy card normalizer enforces authoritative percentage and preserves running/failed counts", () => {
  const sp = normalizeStrategyProgress("dense", {
    total: 20,
    completed: 2,
    running: 2,
    pending: 15,
    failed: 1,
    status: "running",
  });
  assert.equal(sp.progressPercentage, 10);
  assert.equal(sp.running, 2);
  assert.equal(sp.failed, 1);
  assert.equal(sp.status, "running");
});

test("reconcileEvaluationSnapshot prevents stale polling/SSE responses from overwriting newer states", () => {
  const paused = {
    benchmark_id: "bench-1",
    timestamp: "2026-12-11T10:00:00Z",
    total_test_samples: 20,
    strategy_summaries: [],
    recommended_strategy: "",
    summary_markdown_table: "",
    status: "paused",
    paused_at: "2026-12-11T10:02:00Z",
    last_updated: "2026-12-11T10:02:00Z",
    progress: { total_cases: 80, completed_cases: 10, running_cases: 0, pending_cases: 70 },
  };
  const staleRunning = {
    ...paused,
    status: "running",
    paused_at: null,
    last_updated: "2026-12-11T10:01:50Z",
    progress: { total_cases: 80, completed_cases: 9, running_cases: 2, pending_cases: 69 },
  };

  assert.equal(shouldAcceptEvaluationSnapshot(paused, staleRunning), false);
  assert.equal(reconcileEvaluationSnapshot(paused, staleRunning).status, "paused");

  const completed = {
    ...paused,
    status: "completed",
    completed_at: "2026-12-11T10:05:00Z",
    last_updated: "2026-12-11T10:05:00Z",
    progress: { total_cases: 80, completed_cases: 80, running_cases: 0, pending_cases: 0 },
  };
  assert.equal(shouldAcceptEvaluationSnapshot(completed, staleRunning), false);
});

test("reconcileEvaluationSnapshot uses lifecycle_epoch to accept resumes and reject pre-resume paused frames", () => {
  const pausedEpoch1 = {
    benchmark_id: "bench-epoch",
    timestamp: "2026-12-12T10:00:00Z",
    total_test_samples: 20,
    strategy_summaries: [],
    recommended_strategy: "",
    summary_markdown_table: "",
    status: "paused",
    lifecycle_epoch: 1,
    paused_at: "2026-12-12T10:05:00Z",
    last_updated: "2026-12-12T10:05:00Z",
    progress: { total_cases: 80, completed_cases: 60, running_cases: 0, pending_cases: 20 },
  };
  const resumingEpoch2 = {
    ...pausedEpoch1,
    status: "resuming",
    lifecycle_epoch: 2,
    paused_at: null,
    resumed_at: "2026-12-12T10:05:01Z",
    last_updated: "2026-12-12T10:05:01Z",
  };
  // Resuming epoch 2 must override paused epoch 1
  assert.equal(shouldAcceptEvaluationSnapshot(pausedEpoch1, resumingEpoch2), true);
  // Stale epoch 1 paused poll must NEVER flip epoch 2 resuming/running back to paused
  assert.equal(shouldAcceptEvaluationSnapshot(resumingEpoch2, pausedEpoch1), false);

  // Without epoch metadata, older paused timestamp still cannot overwrite newer resuming state
  const pausedNoEpoch = { ...pausedEpoch1, lifecycle_epoch: undefined };
  const resumingNoEpoch = { ...resumingEpoch2, lifecycle_epoch: undefined };
  assert.equal(shouldAcceptEvaluationSnapshot(resumingNoEpoch, pausedNoEpoch), false);
});

test("Pause icon font subset and MaterialIcon/button rendering do not trigger strikethrough overlap", async () => {
  const layoutSrc = await readFile(new URL("../src/app/layout.tsx", import.meta.url), "utf8");
  const iconNamesMatch = layoutSrc.match(/icon_names=([^&"]+)/);
  assert.ok(iconNamesMatch, "Google Fonts Material Symbols icon_names query should exist");
  const icons = iconNamesMatch[1].split(",");
  assert.ok(icons.includes("pause"), "Material Symbols icon_names must include 'pause'");
  assert.ok(icons.includes("play_arrow"), "Material Symbols icon_names must include 'play_arrow'");

  const materialIconSrc = await readFile(
    new URL("../src/components/ui/MaterialIcon.jsx", import.meta.url),
    "utf8"
  );
  assert.ok(materialIconSrc.includes("overflow-hidden"), "MaterialIcon must clip fallback glyphs");
  assert.ok(materialIconSrc.includes('textDecoration: "none"'), "MaterialIcon must disable text-decoration");

  const telemetrySrc = await readFile(
    new URL("../src/components/TelemetryView.tsx", import.meta.url),
    "utf8"
  );
  assert.ok(!telemetrySrc.includes("line-through"), "TelemetryView must not use line-through on buttons");
  assert.ok(telemetrySrc.includes('"Pausing..."'), "TelemetryView must show Pausing... state");
  assert.ok(telemetrySrc.includes('"Cancelling..."'), "TelemetryView must show Cancelling... state");
  assert.ok(telemetrySrc.includes("Pause"), "TelemetryView must render Pause action");
  assert.ok(telemetrySrc.includes("Resume"), "TelemetryView must render Resume action");
  assert.ok(telemetrySrc.includes("Active:"), "TelemetryView must display Active time");
  assert.ok(telemetrySrc.includes("Estimated remaining:"), "TelemetryView must display Estimated remaining time");
  assert.ok(!telemetrySrc.includes("Wall-clock:"), "TelemetryView must keep only Active and Estimated time");
  assert.ok(!telemetrySrc.includes("Paused: {"), "TelemetryView must keep only Active and Estimated time");
  assert.ok(!telemetrySrc.includes("prog.stage"), "TelemetryView must not display internal stage/active timer string");
});

test("Evaluation watcher has zero visibility/focus/unmount abort hooks and survives tab/SSE disconnects", async () => {
  const apiSrc = await readFile(new URL("../src/lib/api.ts", import.meta.url), "utf8");
  const homeSrc = await readFile(new URL("../src/app/RagvionHomeClient.tsx", import.meta.url), "utf8");
  const telemetrySrc = await readFile(new URL("../src/components/TelemetryView.tsx", import.meta.url), "utf8");
  const watcherSrc = await readFile(new URL("../src/lib/evaluationWatcher.ts", import.meta.url), "utf8");

  assert.ok(
    apiSrc.includes("if (timeoutMs > 0)"),
    "linkAbortSignals must skip creating a timer when timeoutMs <= 0 so SSE streams do not self-abort"
  );
  assert.ok(
    apiSrc.includes("options?.signal?.aborted") && apiSrc.includes("isTransientAbort"),
    "watchEvaluationRun must ignore transient background AbortError when caller signal is not aborted"
  );

  // Requirement Section 2: Audit & remove all visibility, focus, blur, pagehide, beforeunload, and unmount AbortController hooks
  for (const [label, src] of [
    ["api.ts", apiSrc],
    ["RagvionHomeClient.tsx", homeSrc],
    ["TelemetryView.tsx", telemetrySrc],
    ["evaluationWatcher.ts", watcherSrc],
  ]) {
    assert.ok(!src.includes("visibilitychange"), `${label} must not listen to visibilitychange`);
    assert.ok(!src.includes("document.visibilityState"), `${label} must not branch on document.visibilityState`);
    assert.ok(!src.includes("window.addEventListener(\"focus\""), `${label} must not hook window focus for eval control`);
    assert.ok(!src.includes("window.addEventListener(\"blur\""), `${label} must not hook window blur for eval control`);
    assert.ok(!src.includes("beforeunload"), `${label} must not hook beforeunload for eval control`);
    assert.ok(!src.includes("pagehide"), `${label} must not hook pagehide for eval control`);
  }
  assert.ok(
    !homeSrc.includes("benchmarkWatchAbortRef"),
    "RagvionHomeClient must delegate evaluation watching to EvaluationWatchManager rather than component-lifecycle AbortController refs"
  );
  assert.ok(
    homeSrc.includes("listEvalRuns(wsId)"),
    "RagvionHomeClient must restore persisted workspace evaluation runs on refresh/workspace load"
  );

  // Test EvaluationWatchManager behavior: UI subscriber unmount never aborts or pauses active watch
  const modSrc = watcherSrc.replace(
    'import { watchEvaluationRun } from "./api";',
    'const watchEvaluationRun = async () => ({ benchmark_id: "noop", timestamp: "", total_test_samples: 0, strategy_summaries: [], recommended_strategy: "", summary_markdown_table: "", status: "completed" });'
  ).replace(
    'import { reconcileEvaluationSnapshot } from "./evaluationSync";',
    ""
  );
  const compiledWatcher = ts.transpileModule(
    syncSource.replace(/export\s+/g, "") + "\n" + modSrc,
    { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 } }
  ).outputText;
  const watcherMod = await import(
    `data:text/javascript;base64,${Buffer.from(compiledWatcher).toString("base64")}`
  );

  let abortedBySubscriberUnmount = false;
  let settleCount = 0;
  let resolveFinal;
  const fakeWatchFn = async (runId, onProgress, options) => {
    options?.signal?.addEventListener("abort", () => {
      abortedBySubscriberUnmount = true;
    });
    onProgress?.({
      benchmark_id: runId,
      timestamp: "2026-12-13T00:00:00Z",
      total_test_samples: 20,
      strategy_summaries: [],
      recommended_strategy: "",
      summary_markdown_table: "",
      status: "running",
      lifecycle_epoch: 1,
      last_updated: "2026-12-13T00:00:05Z",
      progress: { total_cases: 80, completed_cases: 44, running_cases: 2, pending_cases: 34 },
    });
    return new Promise((resolve) => {
      resolveFinal = resolve;
    });
  };

  const mgr = watcherMod.createEvaluationWatcher(fakeWatchFn);
  const seenSnapshots = [];
  const unsubscribe = mgr.subscribe((state) => {
    if (state.snapshot) seenSnapshots.push(state.snapshot);
  });

  mgr.startWatch("run-44", {
    onSettled: () => {
      settleCount += 1;
    },
  });
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(seenSnapshots.at(-1)?.progress?.completed_cases, 44);
  assert.equal(mgr.getState().isWatching, true);

  // Simulate navigating away (component unmounts -> unsubscribe only)
  unsubscribe();
  assert.equal(abortedBySubscriberUnmount, false, "Component unmount must NOT abort active evaluation watcher");
  assert.equal(mgr.getState().isWatching, true);

  // Backend finishes while UI was away, then user returns and re-subscribes
  resolveFinal({
    benchmark_id: "run-44",
    timestamp: "2026-12-13T00:00:00Z",
    total_test_samples: 20,
    strategy_summaries: [],
    recommended_strategy: "hybrid",
    summary_markdown_table: "",
    status: "completed",
    lifecycle_epoch: 1,
    completed_at: "2026-12-13T00:02:00Z",
    last_updated: "2026-12-13T00:02:00Z",
    progress: { total_cases: 80, completed_cases: 80, running_cases: 0, pending_cases: 0 },
  });
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(settleCount, 1);
  assert.equal(mgr.getState().isWatching, false);
  assert.equal(mgr.getState().snapshot?.progress?.completed_cases, 80);
  assert.equal(abortedBySubscriberUnmount, false);
});
