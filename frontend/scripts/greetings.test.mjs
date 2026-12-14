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
  TIME_BASED_GREETINGS,
  getBrowserTimeZone,
  getLocalTimeParts,
  getGreetingPeriodForHour,
  getMsUntilNextGreetingTransition,
  selectDynamicGreeting,
} = mod;

test("displays Working late? greeting at 11:39 PM IST regardless of server/UTC timezone", () => {
  // 2026-12-14T18:09:00.000Z === 23:39 (11:39 PM) in Asia/Kolkata (IST)
  const ist1139pm = new Date("2026-12-14T18:09:00.000Z");
  const result = selectDynamicGreeting({ date: ist1139pm, timeZone: "Asia/Kolkata" });
  assert.equal(result.headline, "Working late? What are we working on?");
  assert.equal(getLocalTimeParts(ist1139pm, "Asia/Kolkata").hour, 23);
  assert.equal(getLocalTimeParts(ist1139pm, "Asia/Kolkata").minute, 39);
});

test("maps all four time ranges and exact hour boundaries accurately in IST", () => {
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

test("uses Intl.DateTimeFormat().resolvedOptions().timeZone and avoids SSR server clock dependency", async () => {
  assert.equal(typeof getBrowserTimeZone(), "string");
  assert.match(greetingsSource, /Intl\.DateTimeFormat\(\)\.resolvedOptions\(\)\.timeZone/);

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
  assert.match(askViewSrc, /getMsUntilNextGreetingTransition/);
  assert.match(askViewSrc, /visibilitychange/);
  assert.match(askViewSrc, /prev\.headline === next\.headline && prev\.subtext === next\.subtext/);
});
