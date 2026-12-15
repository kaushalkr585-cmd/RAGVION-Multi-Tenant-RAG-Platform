import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SRC_ROOT = path.resolve(__dirname, "../src");

const moduleCache = new Map();

async function loadTsModuleAsDataUrl(absPath) {
  const normalized = path.resolve(absPath);
  if (moduleCache.has(normalized)) {
    return moduleCache.get(normalized);
  }

  let source = await readFile(normalized, "utf8");
  if (normalized.endsWith(`${path.sep}motion.ts`)) {
    source = source.replace(
      /^import\s+\{[^}]*\}\s+from\s+["']react["'];?\s*/m,
      "const useState = (i) => [i, () => {}]; const useEffect = () => {};\n"
    );
  }

  let js = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
  }).outputText;

  // Resolve relative TypeScript imports and @/ aliases recursively into ESM data URLs
  const importRegex = /(from\s+["'])([^"']+)(["'])/g;
  const replacements = [];
  let match;
  while ((match = importRegex.exec(js)) !== null) {
    const spec = match[2];
    if (spec.startsWith(".") || spec.startsWith("@/")) {
      const targetBase = spec.startsWith("@/")
        ? path.join(SRC_ROOT, spec.slice(2))
        : path.resolve(path.dirname(normalized), spec);
      const targetTs = targetBase.endsWith(".ts") ? targetBase : `${targetBase}.ts`;
      const targetUrl = await loadTsModuleAsDataUrl(targetTs);
      replacements.push([`${match[1]}${spec}${match[3]}`, `${match[1]}${targetUrl}${match[3]}`]);
    }
  }
  for (const [raw, resolved] of replacements) {
    js = js.replaceAll(raw, resolved);
  }

  const dataUrl = `data:text/javascript;base64,${Buffer.from(js).toString("base64")}`;
  moduleCache.set(normalized, dataUrl);
  return dataUrl;
}

function createMemoryStorage() {
  const store = new Map();
  return {
    getItem(k) {
      return store.has(k) ? store.get(k) : null;
    },
    setItem(k, v) {
      store.set(String(k), String(v));
    },
    removeItem(k) {
      store.delete(String(k));
    },
    clear() {
      store.clear();
    },
  };
}

const greetingsModuleUrl = await loadTsModuleAsDataUrl(
  path.join(SRC_ROOT, "lib/greetings.ts")
);
const mod = await import(greetingsModuleUrl);

const {
  ALL_CATEGORY_KEYS,
  GREETING_CATEGORIES,
  GREETING_HISTORY_STORAGE_KEY,
  GREETING_LIBRARY,
  GREETING_SUBTITLE,
  RECENT_GREETING_HISTORY_LIMIT,
  TIME_BASED_GREETINGS,
  clearGreetingHistory,
  clearSessionGreetingLock,
  extractGreetingStem,
  getBrowserTimeZone,
  getCandidateTierPool,
  getDynamicGreeting,
  getGreetingAnimationDurationMs,
  getGreetingPeriodForHour,
  getLocalTimeParts,
  getMsUntilNextGreetingTransition,
  markSessionGreetingAnimationCompleted,
  readGreetingHistory,
  recordShownGreeting,
  resolveGreetingContext,
  resolveGreetingLifecycleStep,
  selectDynamicGreeting,
  selectIntelligentGreeting,
  tokenizeGreetingHeadline,
} = mod;

test("greeting library provides 300-400 genuinely unique greetings across all 15 categories", () => {
  assert.ok(
    GREETING_LIBRARY.length >= 300 && GREETING_LIBRARY.length <= 400,
    `Expected 300-400 greetings, found ${GREETING_LIBRARY.length}`
  );
  assert.equal(ALL_CATEGORY_KEYS.length, 15);

  const requiredCategories = [
    "morning",
    "afternoon",
    "evening",
    "late_night",
    "professional",
    "conversational",
    "minimalist",
    "creative",
    "ai_themed",
    "productivity",
    "research",
    "document",
    "knowledge_discovery",
    "motivational",
    "saas_premium",
  ];
  for (const cat of requiredCategories) {
    assert.ok(GREETING_CATEGORIES[cat], `Missing category ${cat}`);
    const count = GREETING_LIBRARY.filter((item) => item.category === cat).length;
    assert.ok(count >= 20, `Category ${cat} has too few entries: ${count}`);
  }

  const seenIds = new Set();
  const seenNormalizedTexts = new Set();
  const emojiRegex = /[\p{Extended_Pictographic}]/u;

  for (const entry of GREETING_LIBRARY) {
    assert.ok(entry.id && !seenIds.has(entry.id), `Duplicate or empty ID: ${entry.id}`);
    seenIds.add(entry.id);

    const normalizedText = entry.text
      .toLowerCase()
      .replace(/[^a-z0-9\s]/g, "")
      .replace(/\s+/g, " ")
      .trim();
    assert.ok(
      normalizedText.length >= 4 && !seenNormalizedTexts.has(normalizedText),
      `Duplicate or invalid greeting text: "${entry.text}"`
    );
    seenNormalizedTexts.add(normalizedText);
    assert.equal(emojiRegex.test(entry.text), false, `Unexpected emoji in: ${entry.text}`);
    assert.ok(entry.timePeriods.length >= 1);
    assert.ok(entry.similarityGroup.length >= 3);
  }
});

test("evaluates all required mocked browser-local hours via Date.getHours()", () => {
  const mockedCases = [
    [8, 0, "Good morning. What are we working on?"],
    [13, 0, "Good afternoon. What are we working on?"],
    [18, 0, "Good evening. What are we working on?"],
    [22, 0, "Working late? What are we working on?"],
    [2, 0, "Working late? What are we working on?"],
    [4, 0, "Working late? What are we working on?"],
    [5, 0, "Good morning. What are we working on?"],
    [11, 59, "Good morning. What are we working on?"],
    [12, 0, "Good afternoon. What are we working on?"],
    [16, 59, "Good afternoon. What are we working on?"],
    [17, 0, "Good evening. What are we working on?"],
    [20, 59, "Good evening. What are we working on?"],
    [21, 0, "Working late? What are we working on?"],
    [23, 39, "Working late? What are we working on?"],
    [0, 0, "Working late? What are we working on?"],
    [0, 17, "Working late? What are we working on?"],
    [4, 59, "Working late? What are we working on?"],
  ];

  for (const [hour, minute, expected] of mockedCases) {
    const localDate = new Date(2026, 11, 15, hour, minute, 0);
    assert.equal(getDynamicGreeting(localDate), expected);

    const mockDateWithCustomGetHours = {
      getHours: () => hour,
      getMinutes: () => minute,
      getSeconds: () => 0,
      getMilliseconds: () => 0,
      getFullYear: () => 2026,
      getMonth: () => 11,
      getDate: () => 15,
    };
    assert.equal(getDynamicGreeting(mockDateWithCustomGetHours), expected);
    assert.equal(
      selectDynamicGreeting({ date: localDate }).subtext,
      GREETING_SUBTITLE
    );
  }
});

test("maps exact local timezones cleanly across IST, US, Europe, and Tokyo", () => {
  const instant = new Date("2026-12-14T18:09:00.000Z");
  assert.equal(
    selectDynamicGreeting({ date: instant, timeZone: "Asia/Kolkata" }).headline,
    "Working late? What are we working on?"
  );
  assert.equal(
    selectDynamicGreeting({ date: instant, timeZone: "America/Los_Angeles" }).headline,
    "Good morning. What are we working on?"
  );
  assert.equal(
    selectDynamicGreeting({ date: instant, timeZone: "America/New_York" }).headline,
    "Good afternoon. What are we working on?"
  );
  assert.equal(
    selectDynamicGreeting({ date: instant, timeZone: "Europe/London" }).headline,
    "Good evening. What are we working on?"
  );
  assert.equal(getLocalTimeParts(instant, "Asia/Tokyo").hour, 3);
  assert.equal(
    selectDynamicGreeting({ date: instant, timeZone: "Asia/Tokyo" }).headline,
    "Working late? What are we working on?"
  );

  const cases = [
    ["2026-12-13T23:29:00.000Z", "late", 4, 59],
    ["2026-12-13T23:30:00.000Z", "morning", 5, 0],
    ["2026-12-14T06:29:00.000Z", "morning", 11, 59],
    ["2026-12-14T06:30:00.000Z", "afternoon", 12, 0],
    ["2026-12-14T11:29:00.000Z", "afternoon", 16, 59],
    ["2026-12-14T11:30:00.000Z", "evening", 17, 0],
    ["2026-12-14T15:29:00.000Z", "evening", 20, 59],
    ["2026-12-14T15:30:00.000Z", "late", 21, 0],
  ];
  for (const [isoUtc, expectedPeriod, expectedHour, expectedMinute] of cases) {
    const dt = new Date(isoUtc);
    const parts = getLocalTimeParts(dt, "Asia/Kolkata");
    assert.equal(parts.hour, expectedHour);
    assert.equal(parts.minute, expectedMinute);
    assert.equal(getGreetingPeriodForHour(parts.hour), expectedPeriod);
    assert.equal(
      selectDynamicGreeting({ date: dt, timeZone: "Asia/Kolkata" }).headline,
      TIME_BASED_GREETINGS[expectedPeriod]
    );
  }
});

test("calculates exact transition wakeup delay across boundaries and midnight", () => {
  const preNinePm = new Date("2026-12-14T15:29:30.000Z");
  const waitPreNine = getMsUntilNextGreetingTransition(preNinePm, "Asia/Kolkata");
  assert.ok(waitPreNine >= 30_000 && waitPreNine <= 31_000);

  const preNoon = new Date("2026-12-14T06:29:50.000Z");
  const waitPreNoon = getMsUntilNextGreetingTransition(preNoon, "Asia/Kolkata");
  assert.ok(waitPreNoon >= 10_000 && waitPreNoon <= 11_000);

  const preMidnight = new Date("2026-12-14T18:29:45.000Z");
  const waitPreMidnight = getMsUntilNextGreetingTransition(preMidnight, "Asia/Kolkata");
  assert.ok(waitPreMidnight >= 15_000 && waitPreMidnight <= 16_000);

  const midAfternoon = new Date("2026-12-14T08:30:00.000Z");
  assert.equal(getMsUntilNextGreetingTransition(midAfternoon, "Asia/Kolkata"), 60_000);
});

test("enforces 30-greeting non-repeat history, similarity avoidance, persistence, and pool exhaustion fallback", () => {
  const storage = createMemoryStorage();
  clearGreetingHistory(storage);

  const morningDate = new Date("2026-12-15T03:00:00.000Z"); // 08:30 AM IST
  const chosenIds = [];
  const chosenGroups = [];
  const chosenStems = [];

  // Run 45 sequential selections cleanly without repeating any ID in the last 30 window
  for (let i = 0; i < 45; i += 1) {
    const picked = selectIntelligentGreeting({
      date: morningDate,
      timeZone: "Asia/Kolkata",
      sessionKey: `sess-${i}`,
      storage,
      deterministic: true,
    });

    assert.ok(
      !chosenIds.slice(-RECENT_GREETING_HISTORY_LIMIT).includes(picked.entry.id),
      `Repeated ID ${picked.entry.id} within last ${RECENT_GREETING_HISTORY_LIMIT} selections at step ${i}`
    );
    if (i > 0) {
      assert.notEqual(picked.entry.similarityGroup, chosenGroups[i - 1]);
      assert.notEqual(extractGreetingStem(picked.entry.text), chosenStems[i - 1]);
    }
    assert.ok(picked.entry.timePeriods.includes("morning"));

    recordShownGreeting(picked.entry, { storage, now: 1_700_000_000_000 + i * 1000 });
    chosenIds.push(picked.entry.id);
    chosenGroups.push(picked.entry.similarityGroup);
    chosenStems.push(extractGreetingStem(picked.entry.text));
  }

  const persisted = readGreetingHistory(storage);
  assert.equal(persisted.recentIds.length, RECENT_GREETING_HISTORY_LIMIT);
  assert.equal(persisted.lastId, chosenIds[chosenIds.length - 1]);
  assert.ok(storage.getItem(GREETING_HISTORY_STORAGE_KEY));

  // Verify fallback when tiny pool is exhausted
  const tinyPool = GREETING_LIBRARY.slice(0, 3);
  const exhaustedHistory = {
    recentIds: tinyPool.map((g) => g.id),
    recentSimilarityGroups: [tinyPool[2].similarityGroup],
    recentCategories: [],
    recentStems: [],
    lastId: tinyPool[2].id,
    lastSimilarityGroup: tinyPool[2].similarityGroup,
    lastCategory: tinyPool[2].category,
    lastDisplayedAt: 100,
  };
  const fallbackPool = getCandidateTierPool(tinyPool, exhaustedHistory, tinyPool[2].text);
  assert.ok(fallbackPool.length >= 1);
  assert.ok(fallbackPool.every((g) => g.id !== tinyPool[2].id));
});

test("adapts weighting to genuine document and research context without fabricating activity", () => {
  const emptyCtx = resolveGreetingContext({
    activeSessionId: "",
    hasActiveMessages: false,
    uploadedDocumentCount: 0,
    hasResearchActivity: true, // Should remain false when zero documents are present
  });
  assert.equal(emptyCtx.hasUploadedDocuments, false);
  assert.equal(emptyCtx.hasResearchActivity, false);
  assert.equal(emptyCtx.primaryContext, "new_conversation");
  assert.equal(emptyCtx.allowGreeting, true);

  const docCtx = resolveGreetingContext({
    activeSessionId: "",
    hasActiveMessages: false,
    uploadedDocumentCount: 2,
    hasResearchActivity: false,
  });
  assert.equal(docCtx.hasUploadedDocuments, true);
  assert.equal(docCtx.primaryContext, "document_uploaded");

  const researchCtx = resolveGreetingContext({
    activeSessionId: "",
    hasActiveMessages: false,
    uploadedDocumentCount: 3,
    hasResearchActivity: true,
  });
  assert.equal(researchCtx.hasResearchActivity, true);
  assert.equal(researchCtx.primaryContext, "research_activity");

  const existingConvCtx = resolveGreetingContext({
    activeSessionId: "conv-abc-123",
    hasActiveMessages: true,
  });
  assert.equal(existingConvCtx.isReturningConversation, true);
  assert.equal(existingConvCtx.allowGreeting, false);
});

test("enforces three independent lifecycle states, React Strict Mode safety, and animation locking", () => {
  const storage = createMemoryStorage();
  clearGreetingHistory(storage);
  clearSessionGreetingLock();

  const eveningDt = new Date("2026-12-14T14:22:00.000Z"); // 19:52 IST

  // 1. Auth loading -> greeting waits cleanly without locking early
  const waitingAuth = resolveGreetingLifecycleStep({
    authStatus: "loading",
    greetingSessionKey: "initial-1",
    date: eveningDt,
    timeZone: "Asia/Kolkata",
    storage,
    reducedMotion: false,
  });
  assert.equal(waitingAuth.status, "waiting_auth");
  assert.equal(waitingAuth.snapshot.greetingInitialized, false);
  assert.equal(waitingAuth.snapshot.greetingAnimationCompleted, false);

  // 2. Auth settled -> initializes once, locks greeting, and starts single entrance animation
  const initStep = resolveGreetingLifecycleStep({
    authStatus: "authenticated",
    greetingSessionKey: "initial-1",
    date: eveningDt,
    timeZone: "Asia/Kolkata",
    storage,
    reducedMotion: false,
    randomFn: () => 0.25,
  });
  assert.equal(initStep.status, "initialized");
  assert.equal(initStep.snapshot.greetingInitialized, true);
  assert.equal(initStep.snapshot.greetingAnimationCompleted, false);
  assert.ok(initStep.snapshot.animationRunId > 0);
  const firstHistoryCount = readGreetingHistory(storage).recentIds.length;
  assert.equal(firstHistoryCount, 1);

  // 3. React Strict Mode remount / sidebar refresh while animating -> preserves same greeting & in-progress animation
  const strictRemount = resolveGreetingLifecycleStep({
    authStatus: "authenticated",
    greetingSessionKey: "initial-1",
    date: eveningDt,
    timeZone: "Asia/Kolkata",
    storage,
    reducedMotion: false,
  });
  assert.equal(strictRemount.status, "preserved");
  assert.equal(strictRemount.snapshot.greetingInitialized, true);
  assert.equal(strictRemount.snapshot.greetingAnimationCompleted, false);
  assert.equal(strictRemount.snapshot.activeGreeting.id, initStep.snapshot.activeGreeting.id);
  assert.equal(readGreetingHistory(storage).recentIds.length, 1);

  // 4. Animation completes -> subsequent React re-renders never replay entrance animation
  assert.equal(
    markSessionGreetingAnimationCompleted("initial-1", initStep.snapshot.animationRunId),
    true
  );
  const afterRerender = resolveGreetingLifecycleStep({
    authStatus: "authenticated",
    greetingSessionKey: "initial-1",
    date: eveningDt,
    timeZone: "Asia/Kolkata",
    storage,
    reducedMotion: false,
  });
  assert.equal(afterRerender.status, "preserved");
  assert.equal(afterRerender.snapshot.greetingAnimationCompleted, true);
  assert.equal(afterRerender.snapshot.activeGreeting.id, initStep.snapshot.activeGreeting.id);

  // 5. Opening existing conversation -> never generates or replaces conversation content
  const returningConv = resolveGreetingLifecycleStep({
    authStatus: "authenticated",
    greetingSessionKey: "initial-1",
    activeSessionId: "conv-existing-77",
    hasActiveMessages: true,
    date: eveningDt,
    timeZone: "Asia/Kolkata",
    storage,
  });
  assert.equal(returningConv.status, "returning_conversation");
  assert.equal(returningConv.snapshot.greetingInitialized, false);

  // 6. Reduced motion -> greetingAnimationCompleted starts true immediately
  const reducedInit = resolveGreetingLifecycleStep({
    authStatus: "unauthenticated",
    greetingSessionKey: "draft-reduced",
    date: eveningDt,
    timeZone: "Asia/Kolkata",
    storage,
    reducedMotion: true,
    randomFn: () => 0.65,
  });
  assert.equal(reducedInit.status, "initialized");
  assert.equal(reducedInit.snapshot.greetingInitialized, true);
  assert.equal(reducedInit.snapshot.greetingAnimationCompleted, true);
});

test("animation tokenizer preserves natural spaces for copy-paste and CSS/UI enforce reduced-motion", async () => {
  assert.equal(typeof getBrowserTimeZone(), "string");

  const tokens = tokenizeGreetingHeadline("Quiet hours, curious minds.");
  assert.equal(tokens.length, 4);
  const reconstructed = tokens
    .map((t) => `${t.word}${t.trailingSpace ? " " : ""}`)
    .join("");
  assert.equal(reconstructed, "Quiet hours, curious minds.");
  assert.ok(getGreetingAnimationDurationMs("Quiet hours, curious minds.") >= 360);

  const css = await readFile(new URL("../src/app/globals.css", import.meta.url), "utf8");
  assert.match(css, /@keyframes ragvion-greeting-word/);
  assert.match(css, /@keyframes ragvion-greeting-subtext/);
  assert.match(css, /@media \(prefers-reduced-motion: reduce\)[\s\S]*\.ragvion-greeting-word/);

  const dynamicComp = await readFile(
    new URL("../src/components/DynamicGreeting.tsx", import.meta.url),
    "utf8"
  );
  assert.match(dynamicComp, /select-text/);
  assert.match(dynamicComp, /data-greeting-initialized/);
  assert.match(dynamicComp, /data-greeting-animation-completed/);
  assert.match(dynamicComp, /onAnimationComplete/);

  const layoutSrc = await readFile(
    new URL("../src/app/(workspace)/layout.tsx", import.meta.url),
    "utf8"
  );
  assert.doesNotMatch(layoutSrc, /selectDynamicGreeting/);
  assert.match(layoutSrc, /initialGreeting=\{null\}/);

  const homeSrc = await readFile(
    new URL("../src/app/RagvionHomeClient.tsx", import.meta.url),
    "utf8"
  );
  assert.match(homeSrc, /conversationInitialized/);
  assert.match(homeSrc, /handleNewSession[\s\S]*setGreetingSessionKey\(`draft-\$\{Date\.now\(\)\}/);
  assert.match(homeSrc, /handleSelectWorkspace[\s\S]*setGreetingSessionKey\(`draft-\$\{Date\.now\(\)\}/);
});
