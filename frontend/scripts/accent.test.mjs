import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import ts from "typescript";

const accentSource = await readFile(
  new URL("../src/lib/accent.ts", import.meta.url),
  "utf8"
);
const compiled = ts.transpileModule(accentSource, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText;
const mod = await import(
  `data:text/javascript;base64,${Buffer.from(compiled).toString("base64")}`
);

const {
  ACCENT_PRESETS,
  ACCENT_STORAGE_KEY,
  DEFAULT_ACCENT_COLOR,
  normalizeHexColor,
  isValidHexColor,
  resolvePresetForHex,
  deriveAccentTokens,
  readStoredAccent,
  persistAccent,
  applyAccentToDocument,
  ACCENT_INIT_SCRIPT,
  hexToRgb,
  rgbToHex,
  rgbToHsv,
  hsvToRgb,
  hexToHsv,
  hsvToHex,
  clampRgbChannel,
} = mod;

test("ACCENT_PRESETS defines the 7 approved non-neon presets with White default", () => {
  assert.equal(DEFAULT_ACCENT_COLOR, "#F1F1F1");
  assert.deepEqual(
    ACCENT_PRESETS.map((p) => [p.id, p.hex]),
    [
      ["white", "#F1F1F1"],
      ["champagne", "#B69A69"],
      ["blue", "#6489B8"],
      ["green", "#6E9B7D"],
      ["amber", "#C39A52"],
      ["orange", "#C47B48"],
      ["silver", "#A9ADB0"],
    ]
  );
  assert.equal(resolvePresetForHex("#b69a69"), "champagne");
  assert.equal(resolvePresetForHex("#6489B8"), "blue");
  assert.equal(resolvePresetForHex("#2D5A7B"), "custom");
});

test("HEX validation accepts #RRGGBB and rejects invalid values", () => {
  assert.equal(normalizeHexColor("#b69a69"), "#B69A69");
  assert.equal(normalizeHexColor("6e9b7d"), "#6E9B7D");
  assert.equal(isValidHexColor("#F1F1F1"), true);
  assert.equal(normalizeHexColor("#FFF"), null);
  assert.equal(normalizeHexColor("not-a-color"), null);
  assert.equal(normalizeHexColor("#GGGGGG"), null);
  assert.equal(normalizeHexColor("#1234567"), null);
  assert.equal(isValidHexColor(""), false);
});

test("deriveAccentTokens guarantees readable foreground contrast across light and dark accents", () => {
  const whiteTokens = deriveAccentTokens("#F1F1F1", "dark");
  assert.equal(whiteTokens.foreground, "#141413");
  assert.equal(whiteTokens.primary, "#F1F1F1");

  const champagneTokens = deriveAccentTokens("#B69A69", "dark");
  assert.equal(champagneTokens.foreground, "#141413");
  assert.match(champagneTokens.subtle, /^rgba\(182, 154, 105,/);

  const deepBlueTokens = deriveAccentTokens("#1E3A5F", "dark");
  assert.equal(deepBlueTokens.foreground, "#FFFFFF");

  const invalidFallback = deriveAccentTokens("invalid", "light");
  assert.equal(invalidFallback.primary, DEFAULT_ACCENT_COLOR);
});

test("persistAccent, readStoredAccent, and applyAccentToDocument update CSS variables", () => {
  const map = new Map();
  const store = {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => map.set(k, String(v)),
  };
  assert.equal(readStoredAccent(store), null);
  persistAccent("#6489b8", store);
  assert.equal(map.get(ACCENT_STORAGE_KEY), "#6489B8");
  assert.equal(readStoredAccent(store), "#6489B8");

  const props = new Map();
  const mockDoc = {
    documentElement: {
      dataset: {},
      style: {
        setProperty: (k, v) => props.set(k, v),
      },
    },
  };
  applyAccentToDocument("#6E9B7D", "dark", mockDoc);
  assert.equal(props.get("--accent-primary"), "#6E9B7D");
  assert.ok(props.get("--accent-hover"));
  assert.ok(props.get("--accent-foreground"));
  assert.ok(props.get("--accent-subtle"));
  assert.ok(props.get("--accent-border"));
  assert.ok(props.get("--accent-focus-ring"));
  assert.ok(props.get("--ambient-primary"));
  assert.ok(props.get("--ambient-bronze"));
  assert.ok(props.get("--ambient-secondary"));
  assert.equal(mockDoc.documentElement.dataset.accent, "green");

  // Pre-paint script references canonical storage key and default hex
  assert.ok(ACCENT_INIT_SCRIPT.includes(ACCENT_STORAGE_KEY));
  assert.ok(ACCENT_INIT_SCRIPT.includes(DEFAULT_ACCENT_COLOR));
});

test("HSV/RGB/HEX conversions round-trip accurately across all presets and edge cases", () => {
  for (const preset of ACCENT_PRESETS) {
    const hsv = hexToHsv(preset.hex);
    const roundTrip = hsvToHex(hsv.h, hsv.s, hsv.v);
    assert.equal(roundTrip, preset.hex, `Round-trip failed for ${preset.id}`);
    const rgb = hexToRgb(preset.hex);
    assert.equal(rgbToHex(rgb.r, rgb.g, rgb.b), preset.hex);
    const hsv2 = rgbToHsv(rgb.r, rgb.g, rgb.b);
    const rgb2 = hsvToRgb(hsv2.h, hsv2.s, hsv2.v);
    assert.ok(Math.abs(rgb2.r - rgb.r) <= 1);
    assert.ok(Math.abs(rgb2.g - rgb.g) <= 1);
    assert.ok(Math.abs(rgb2.b - rgb.b) <= 1);
  }
  assert.equal(hsvToHex(0, 0, 0), "#000000");
  assert.equal(hsvToHex(0, 0, 100), "#FFFFFF");
  assert.equal(clampRgbChannel(-5), 0);
  assert.equal(clampRgbChannel(300), 255);
  assert.equal(clampRgbChannel(Number.NaN), 0);
});
