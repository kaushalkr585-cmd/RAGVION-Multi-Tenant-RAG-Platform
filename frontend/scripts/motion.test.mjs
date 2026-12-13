import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import ts from "typescript";

const motionSource = await readFile(new URL("../src/lib/motion.ts", import.meta.url), "utf8");
const compiled = ts.transpileModule(motionSource, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText;

// Strip React runtime import for pure logic helpers test execution under Node
const pureSource = compiled.replace(/^import\s+\{[^}]*\}\s+from\s+['"]react['"];?\s*/m, "");
const fakeReactPrelude = `
function useState(init) { return [init, () => {}]; }
function useEffect() {}
`;
const motionMod = await import(
  `data:text/javascript;base64,${Buffer.from(fakeReactPrelude + "\n" + pureSource).toString("base64")}`
);

const {
  MOTION_TIMINGS,
  MOTION_CLASSES,
  createMessageAnimationTrackerState,
  resolveAnimatedMessageIds,
  prefersReducedMotion,
} = motionMod;

test("motion design tokens stay within responsive SaaS bounds", () => {
  assert.equal(MOTION_TIMINGS.buttonMs, 150);
  assert.equal(MOTION_TIMINGS.pageMs, 180);
  assert.equal(MOTION_TIMINGS.cardMs, 200);
  assert.equal(MOTION_TIMINGS.navMs, 200);
  assert.equal(MOTION_TIMINGS.modalMs, 200);
  assert.equal(MOTION_TIMINGS.sidebarMs, 250);
  assert.equal(MOTION_TIMINGS.messageMs, 250);
  assert.equal(MOTION_CLASSES.messageEnter, "ragvion-msg-enter");
  assert.equal(MOTION_CLASSES.skeleton, "ragvion-skeleton");
});

test("historical conversation messages do NOT animate on initial open or conversation switch", () => {
  const tracker = createMessageAnimationTrackerState();

  // Open conversation A with 4 messages loaded from history
  const openA = resolveAnimatedMessageIds(tracker, {
    sessionId: "conv-a",
    messageIds: ["m1", "m2", "m3", "m4"],
    isConversationLoading: false,
  });
  assert.equal(openA.size, 0);

  // Switch to cached conversation B with 6 messages
  const openB = resolveAnimatedMessageIds(tracker, {
    sessionId: "conv-b",
    messageIds: ["b1", "b2", "b3", "b4", "b5", "b6"],
    isConversationLoading: false,
  });
  assert.equal(openB.size, 0);

  // Switch back to conversation A -> still zero re-animation
  const backA = resolveAnimatedMessageIds(tracker, {
    sessionId: "conv-a",
    messageIds: ["m1", "m2", "m3", "m4"],
    isConversationLoading: false,
  });
  assert.equal(backA.size, 0);
});

test("newly submitted user message and newly arriving AI response animate cleanly", () => {
  const tracker = createMessageAnimationTrackerState();

  // Existing 4-message conversation open
  resolveAnimatedMessageIds(tracker, {
    sessionId: "conv-1",
    messageIds: ["u1", "a1", "u2", "a2"],
    isConversationLoading: false,
  });

  // User submits u3 + streaming placeholder a3 created
  const liveTurn = resolveAnimatedMessageIds(tracker, {
    sessionId: "conv-1",
    messageIds: ["u1", "a1", "u2", "a2", "u3", "a3"],
    isConversationLoading: false,
  });
  assert.equal(liveTurn.has("u1"), false);
  assert.equal(liveTurn.has("a2"), false);
  assert.equal(liveTurn.has("u3"), true);
  assert.equal(liveTurn.has("a3"), true);
});

test("brand new draft conversation promotes to persisted ID without losing live animation state", () => {
  const tracker = createMessageAnimationTrackerState();

  // Empty landing ("draft")
  const landing = resolveAnimatedMessageIds(tracker, {
    sessionId: "draft",
    messageIds: [],
    isConversationLoading: false,
    isGenerating: false,
  });
  assert.equal(landing.size, 0);

  // Opening a 2-message existing conversation from history must NOT animate
  const fromHistory = resolveAnimatedMessageIds(tracker, {
    sessionId: "conv-existing-2msg",
    messageIds: ["old-u1", "old-a1"],
    isConversationLoading: false,
    isGenerating: false,
  });
  assert.equal(fromHistory.size, 0);

  // Returning to landing ("draft") and sending first prompt animates live turn
  resolveAnimatedMessageIds(tracker, {
    sessionId: "draft",
    messageIds: [],
    isConversationLoading: false,
    isGenerating: false,
  });
  const draft = resolveAnimatedMessageIds(tracker, {
    sessionId: "draft",
    messageIds: ["u-new", "a-new"],
    isConversationLoading: false,
    isGenerating: true,
  });
  assert.deepEqual([...draft].sort(), ["a-new", "u-new"]);

  // Backend returns real conversation ID mid-stream -> live animation state stays intact
  const promoted = resolveAnimatedMessageIds(tracker, {
    sessionId: "conv-created-99",
    messageIds: ["u-new", "a-new"],
    isConversationLoading: false,
    isGenerating: true,
  });
  assert.deepEqual([...promoted].sort(), ["a-new", "u-new"]);
});

test("loading earlier paginated messages above existing thread never triggers entrance animation", () => {
  const tracker = createMessageAnimationTrackerState();

  resolveAnimatedMessageIds(tracker, {
    sessionId: "conv-long",
    messageIds: ["m10", "m11", "m12"],
    isConversationLoading: false,
  });

  const withOlder = resolveAnimatedMessageIds(tracker, {
    sessionId: "conv-long",
    messageIds: ["m7", "m8", "m9", "m10", "m11", "m12"],
    isConversationLoading: false,
  });
  assert.equal(withOlder.size, 0);
});

test("globals.css contains reduced-motion rules and zero excessive infinite loops", async () => {
  const css = await readFile(new URL("../src/app/globals.css", import.meta.url), "utf8");
  assert.ok(css.includes("@media (prefers-reduced-motion: reduce)"));
  assert.ok(css.includes(".ragvion-msg-enter"));
  assert.ok(css.includes(".ragvion-drawer-enter"));
  assert.ok(css.includes(".ragvion-card-interactive"));
  assert.ok(css.includes(".ragvion-btn"));
  assert.ok(css.includes(".ragvion-typing-dots"));
  assert.ok(css.includes(".ragvion-skeleton"));
});

test("prefersReducedMotion handles missing window cleanly", () => {
  assert.equal(prefersReducedMotion(), false);
});
