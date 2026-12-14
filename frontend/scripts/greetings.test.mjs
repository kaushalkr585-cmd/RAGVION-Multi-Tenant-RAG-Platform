import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import ts from "typescript";

const greetingsSource = await readFile(new URL("../src/lib/greetings.ts", import.meta.url), "utf8");
const compiled = ts.transpileModule(greetingsSource, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText;
const mod = await import(
  `data:text/javascript;base64,${Buffer.from(compiled).toString("base64")}`
);

const {
  GREETING_SUBTITLE,
  TIME_BASED_GREETINGS,
  TIME_BASED_GREETING_VARIANTS,
  getBrowserTimeZone,
  getDynamicGreeting,
  getLocalTimeParts,
  getGreetingPeriodForHour,
  getMsUntilNextGreetingTransition,
  selectDynamicGreeting,
} = mod;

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
    [22, 0, "Working late? What are we working on?"],
    [23, 39, "Working late? What are we working on?"],
    [0, 0, "Working late? What are we working on?"],
    [0, 17, "Working late? What are we working on?"],
    [2, 0, "Working late? What are we working on?"],
    [4, 0, "Working late? What are we working on?"],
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
      "Ask about your files and follow answers back to their sources."
    );
  }
});

test("displays Working late? greeting at 11:39 PM IST regardless of server/UTC timezone", () => {
  const ist1139pm = new Date("2026-12-14T18:09:00.000Z");
  const result = selectDynamicGreeting({ date: ist1139pm, timeZone: "Asia/Kolkata" });
  assert.equal(result.headline, "Working late? What are we working on?");
  assert.equal(result.subtext, GREETING_SUBTITLE);
  assert.equal(getLocalTimeParts(ist1139pm, "Asia/Kolkata").hour, 23);
  assert.equal(getLocalTimeParts(ist1139pm, "Asia/Kolkata").minute, 39);
});

test("maps all four time ranges and exact hour boundaries accurately in explicit IST timezone", () => {
  const cases = [
    ["2026-12-13T23:29:00.000Z", "late", 4, 59],
    ["2026-12-13T23:30:00.000Z", "morning", 5, 0],
    ["2026-12-14T06:29:00.000Z", "morning", 11, 59],
    ["2026-12-14T06:30:00.000Z", "afternoon", 12, 0],
    ["2026-12-14T11:29:00.000Z", "afternoon", 16, 59],
    ["2026-12-14T11:30:00.000Z", "evening", 17, 0],
    ["2026-12-14T15:29:00.000Z", "evening", 20, 59],
    ["2026-12-14T15:30:00.000Z", "late", 21, 0],
    ["2026-12-14T18:29:00.000Z", "late", 23, 59],
    ["2026-12-14T18:30:00.000Z", "late", 0, 0],
  ];

  for (const [isoUtc, expectedPeriod, expectedHour, expectedMinute] of cases) {
    const dt = new Date(isoUtc);
    const parts = getLocalTimeParts(dt, "Asia/Kolkata");
    assert.equal(parts.hour, expectedHour, `Expected hour ${expectedHour} for ${isoUtc}`);
    assert.equal(parts.minute, expectedMinute, `Expected minute ${expectedMinute} for ${isoUtc}`);
    assert.equal(getGreetingPeriodForHour(parts.hour), expectedPeriod);
    assert.equal(
      selectDynamicGreeting({ date: dt, timeZone: "Asia/Kolkata" }).headline,
      TIME_BASED_GREETINGS[expectedPeriod]
    );
  }
});

test("supports global users across multiple timezones at the same UTC instant", () => {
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

  const tokyoParts = getLocalTimeParts(instant, "Asia/Tokyo");
  assert.equal(tokyoParts.hour, 3);
  assert.equal(tokyoParts.dateKey, "2026-12-15");
  assert.equal(
    selectDynamicGreeting({ date: instant, timeZone: "Asia/Tokyo" }).headline,
    "Working late? What are we working on?"
  );
});

test("calculates exact transition wakeup delay across boundaries and midnight", () => {
  const preNinePm = new Date("2026-12-14T15:29:30.000Z"); // 20:59:30 IST -> 30s to 21:00
  const waitPreNine = getMsUntilNextGreetingTransition(preNinePm, "Asia/Kolkata");
  assert.ok(waitPreNine >= 30_000 && waitPreNine <= 31_000, `Unexpected waitPreNine=${waitPreNine}`);

  const preNoon = new Date("2026-12-14T06:29:50.000Z"); // 11:59:50 IST -> 10s to 12:00
  const waitPreNoon = getMsUntilNextGreetingTransition(preNoon, "Asia/Kolkata");
  assert.ok(waitPreNoon >= 10_000 && waitPreNoon <= 11_000, `Unexpected waitPreNoon=${waitPreNoon}`);

  const preMidnight = new Date("2026-12-14T18:29:45.000Z"); // 23:59:45 IST -> 15s to 24:00
  const waitPreMidnight = getMsUntilNextGreetingTransition(preMidnight, "Asia/Kolkata");
  assert.ok(waitPreMidnight >= 15_000 && waitPreMidnight <= 16_000, `Unexpected waitPreMidnight=${waitPreMidnight}`);

  const midAfternoon = new Date("2026-12-14T08:30:00.000Z"); // 14:00:00 IST -> capped at 60s
  const waitMid = getMsUntilNextGreetingTransition(midAfternoon, "Asia/Kolkata");
  assert.equal(waitMid, 60_000);
});

test("greeting never persists to storage, renders statically and selectable without animations, and avoids SSR clock", async () => {
  assert.equal(typeof getBrowserTimeZone(), "string");
  assert.match(greetingsSource, /date\.getHours\(\)/);
  assert.doesNotMatch(greetingsSource, /localStorage|sessionStorage|cookie/);

  const layoutSrc = await readFile(
    new URL("../src/app/(workspace)/layout.tsx", import.meta.url),
    "utf8"
  );
  assert.doesNotMatch(layoutSrc, /selectDynamicGreeting/);
  assert.match(layoutSrc, /initialGreeting=\{null\}/);

  const askViewSrc = await readFile(
    new URL("../src/components/UnifiedAskView.tsx", import.meta.url),
    "utf8"
  );
  assert.match(askViewSrc, /useIsomorphicLayoutEffect/);
  assert.match(askViewSrc, /getMsUntilNextGreetingTransition/);
  assert.match(askViewSrc, /visibilitychange/);
  assert.match(askViewSrc, /prev\.headline === next\.headline && prev\.subtext === next\.subtext/);
  assert.match(askViewSrc, /<h1[^>]*select-text/);
  assert.match(askViewSrc, /<p[^>]*select-text/);
  assert.doesNotMatch(askViewSrc, /<h1[^>]*select-none/);
  assert.doesNotMatch(askViewSrc, /<h1[^>]*ragvion-/);
  assert.doesNotMatch(askViewSrc, /<div[^>]*opacity-0 select-none[^>]*>[\s\S]*greeting/);

  const homeClientSrc = await readFile(
    new URL("../src/app/RagvionHomeClient.tsx", import.meta.url),
    "utf8"
  );
  assert.match(homeClientSrc, /handleNewSession[\s\S]*setGreetingSessionKey\(`draft-\$\{Date\.now\(\)\}/);
  assert.match(homeClientSrc, /handleClearGuestSession[\s\S]*setGreetingSessionKey\(`draft-\$\{Date\.now\(\)\}/);
  assert.match(homeClientSrc, /onDeleteSession[\s\S]*setGreetingSessionKey\(`draft-\$\{Date\.now\(\)\}/);
});

test("rotates varied time-aware greetings across refreshes and New Chat without back-to-back repeats", () => {
  for (const period of ["morning", "afternoon", "evening", "late"]) {
    const pool = TIME_BASED_GREETING_VARIANTS[period];
    assert.ok(Array.isArray(pool) && pool.length >= 8, `Expected >=8 variants for ${period}`);
    assert.equal(pool[0], TIME_BASED_GREETINGS[period]);
    assert.equal(new Set(pool).size, pool.length, `Expected unique variants for ${period}`);
  }

  // Test late-night 01:49 AM IST across 25 New Chat / refresh transitions
  const ist0149am = new Date("2026-12-14T20:19:00.000Z"); // 01:49 AM IST
  const seen = new Set();
  let previous = null;
  for (let i = 0; i < 25; i += 1) {
    const picked = selectDynamicGreeting({
      date: ist0149am,
      timeZone: "Asia/Kolkata",
      sessionKey: `draft-${1797279540000 + i * 137}-key${i}`,
      excludeHeadline: previous,
    });
    assert.ok(
      TIME_BASED_GREETING_VARIANTS.late.includes(picked.headline),
      `Unexpected non-late headline at 01:49 AM IST: ${picked.headline}`
    );
    assert.notEqual(
      picked.headline,
      previous,
      `Greeting repeated back-to-back on transition ${i}: ${picked.headline}`
    );
    assert.equal(picked.subtext, GREETING_SUBTITLE);
    seen.add(picked.headline);
    previous = picked.headline;
  }
  assert.ok(seen.size >= 4, `Expected varied greetings at 01:49 AM IST, saw only ${seen.size}`);

  // Also test morning window when excluding previous headline
  const morningDt = new Date(2026, 11, 15, 8, 30, 0);
  const firstMorning = selectDynamicGreeting({ date: morningDt, sessionKey: "initial-a" });
  const nextMorning = selectDynamicGreeting({
    date: morningDt,
    sessionKey: "initial-a",
    excludeHeadline: firstMorning.headline,
  });
  assert.notEqual(nextMorning.headline, firstMorning.headline);
  assert.ok(TIME_BASED_GREETING_VARIANTS.morning.includes(nextMorning.headline));
});
