import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import vm from "node:vm";
import ts from "typescript";

const themeSource = await readFile(new URL("../src/lib/theme.ts", import.meta.url), "utf8");
const compiled = ts.transpileModule(themeSource, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText;
const themeMod = await import(
  `data:text/javascript;base64,${Buffer.from(compiled).toString("base64")}`
);

const {
  THEME_STORAGE_KEY,
  LEGACY_THEME_STORAGE_KEY,
  THEME_INIT_SCRIPT,
  readStoredManualTheme,
  migrateLegacyThemePreference,
  persistManualTheme,
  detectSystemTheme,
  resolveActiveTheme,
  applyThemeToDocument,
  reconcileAccountTheme,
  mergeSavedPreferences,
  createPreferenceSaveQueue,
} = themeMod;

function createMockStorage(initial = {}) {
  const map = new Map(Object.entries(initial));
  return {
    getItem(key) {
      return map.has(key) ? map.get(key) : null;
    },
    setItem(key, value) {
      map.set(key, String(value));
    },
    dump() {
      return Object.fromEntries(map.entries());
    },
  };
}

function createMockDocument(initialDark = false) {
  const classes = new Set(initialDark ? ["dark"] : []);
  const dataset = {};
  return {
    documentElement: {
      dataset,
      classList: {
        add: (cls) => classes.add(cls),
        remove: (cls) => classes.delete(cls),
        contains: (cls) => classes.has(cls),
      },
    },
  };
}

function runPrePaintScript({ storage, systemDark, doc }) {
  const sandbox = {
    localStorage: storage,
    window: {
      matchMedia: () => ({ matches: Boolean(systemDark) }),
    },
    document: doc,
  };
  vm.runInNewContext(THEME_INIT_SCRIPT, sandbox);
}

test("selecting Dark Mode persists 'dark' across canonical and legacy keys and applies .dark class", () => {
  const storage = createMockStorage();
  const doc = createMockDocument(false);

  persistManualTheme("dark", storage);
  applyThemeToDocument("dark", doc);

  assert.equal(storage.getItem(THEME_STORAGE_KEY), "dark");
  assert.equal(storage.getItem(LEGACY_THEME_STORAGE_KEY), "dark");
  assert.equal(readStoredManualTheme(storage), "dark");
  assert.equal(doc.documentElement.classList.contains("dark"), true);
  assert.equal(doc.documentElement.dataset.theme, "dark");
});

test("switching to Light Mode persists 'light' and clears .dark class", () => {
  const storage = createMockStorage({ [THEME_STORAGE_KEY]: "dark" });
  const doc = createMockDocument(true);

  persistManualTheme("light", storage);
  applyThemeToDocument("light", doc);

  assert.equal(storage.getItem(THEME_STORAGE_KEY), "light");
  assert.equal(storage.getItem(LEGACY_THEME_STORAGE_KEY), "light");
  assert.equal(readStoredManualTheme(storage), "light");
  assert.equal(doc.documentElement.classList.contains("dark"), false);
  assert.equal(doc.documentElement.dataset.theme, "light");
});

test("manual Dark or Light preference is NEVER overwritten by OS prefers-color-scheme", () => {
  // User manually chose Dark while OS prefers Light
  const darkStorage = createMockStorage({ [THEME_STORAGE_KEY]: "dark" });
  const darkDoc = createMockDocument(false);
  runPrePaintScript({ storage: darkStorage, systemDark: false, doc: darkDoc });
  assert.equal(darkDoc.documentElement.classList.contains("dark"), true);
  assert.deepEqual(
    resolveActiveTheme({
      storage: darkStorage,
      matchMedia: () => ({ matches: false }),
    }),
    { theme: "dark", source: "manual" }
  );

  // User manually chose Light while OS prefers Dark
  const lightStorage = createMockStorage({ [THEME_STORAGE_KEY]: "light" });
  const lightDoc = createMockDocument(true);
  runPrePaintScript({ storage: lightStorage, systemDark: true, doc: lightDoc });
  assert.equal(lightDoc.documentElement.classList.contains("dark"), false);
  assert.deepEqual(
    resolveActiveTheme({
      storage: lightStorage,
      matchMedia: () => ({ matches: true }),
    }),
    { theme: "light", source: "manual" }
  );
});

test("OS prefers-color-scheme is used ONLY when the user has never selected a theme, without writing manual override", () => {
  const darkEnvStorage = createMockStorage();
  const darkDoc = createMockDocument(false);
  runPrePaintScript({ storage: darkEnvStorage, systemDark: true, doc: darkDoc });
  assert.equal(darkDoc.documentElement.classList.contains("dark"), true);
  assert.equal(darkEnvStorage.getItem(THEME_STORAGE_KEY), null);
  assert.deepEqual(
    resolveActiveTheme({
      storage: darkEnvStorage,
      matchMedia: () => ({ matches: true }),
    }),
    { theme: "dark", source: "system" }
  );

  const lightEnvStorage = createMockStorage();
  const lightDoc = createMockDocument(true);
  runPrePaintScript({ storage: lightEnvStorage, systemDark: false, doc: lightDoc });
  assert.equal(lightDoc.documentElement.classList.contains("dark"), false);
  assert.equal(lightEnvStorage.getItem(THEME_STORAGE_KEY), null);
  assert.equal(detectSystemTheme(() => ({ matches: false })), "light");
});

test("migrates pre-existing legacy ragvion_theme key into canonical ragvion-theme pre-paint and cleanly", () => {
  const storage = createMockStorage({ [LEGACY_THEME_STORAGE_KEY]: "dark" });
  const doc = createMockDocument(false);
  runPrePaintScript({ storage, systemDark: false, doc });
  assert.equal(doc.documentElement.classList.contains("dark"), true);
  assert.equal(storage.getItem(THEME_STORAGE_KEY), "dark");

  const storage2 = createMockStorage({ [LEGACY_THEME_STORAGE_KEY]: "light" });
  assert.equal(migrateLegacyThemePreference(storage2), "light");
  assert.equal(storage2.getItem(THEME_STORAGE_KEY), "light");
});

test("login / profile restoration never overwrites manual Dark Mode with backend default 'light'", () => {
  const storage = createMockStorage({ [THEME_STORAGE_KEY]: "dark" });
  const profile = {
    user_id: "user_1",
    signed_in: true,
    preferences: {
      theme: "light",
      default_retrieval_strategy: "hybrid_rerank",
      default_query_mode: "rewrite",
      default_chunking_strategy: "recursive",
      default_chunk_size: 500,
      default_top_k: 4,
      knowledge_mode: "hybrid_knowledge",
      enable_guardrails: true,
      mask_pii_in_traces: true,
      enable_streaming: true,
      participate_ab_tests: true,
    },
  };

  const result = reconcileAccountTheme(profile, { storage });
  assert.equal(result.account.preferences.theme, "dark");
  assert.equal(result.activeThemeOverride, "dark");
  assert.equal(result.shouldSyncBackendTheme, "dark");
});

test("brand new account DB default 'light' never hijacks Dark OS theme when user made no manual choice", () => {
  const storage = createMockStorage();
  const profile = {
    user_id: "user_new",
    signed_in: true,
    preferences: { theme: "light" },
  };
  const result = reconcileAccountTheme(profile, { storage });
  assert.equal(result.activeThemeOverride, null);
  assert.equal(result.shouldSyncBackendTheme, null);

  // Explicit DB "dark" saved previously restores on a fresh browser
  const darkAccount = reconcileAccountTheme(
    { user_id: "user_existing", signed_in: true, preferences: { theme: "dark" } },
    { storage }
  );
  assert.equal(darkAccount.activeThemeOverride, "dark");
});

test("saving non-theme preferences preserves active manual theme against stale account state", () => {
  const storage = createMockStorage({ [THEME_STORAGE_KEY]: "dark" });
  const stalePayload = {
    theme: "light",
    default_retrieval_strategy: "hybrid_rerank",
    default_query_mode: "rewrite",
    default_chunking_strategy: "recursive",
    default_chunk_size: 500,
    default_top_k: 4,
    knowledge_mode: "strict_document",
    enable_guardrails: true,
    mask_pii_in_traces: true,
    enable_streaming: true,
    participate_ab_tests: true,
  };

  const merged = mergeSavedPreferences(stalePayload, { storage });
  assert.equal(merged.theme, "dark");
  assert.equal(merged.knowledge_mode, "strict_document");

  // Explicit theme update allows changing to Light
  const explicitLight = mergeSavedPreferences(
    { ...stalePayload, theme: "light" },
    { storage, explicitThemeUpdate: true }
  );
  assert.equal(explicitLight.theme, "light");
});

test("throwing localStorage does not crash theme helpers or pre-paint script", () => {
  const brokenStorage = {
    getItem() {
      throw new Error("SecurityError");
    },
    setItem() {
      throw new Error("QuotaExceededError");
    },
  };
  const doc = createMockDocument(false);
  assert.doesNotThrow(() => {
    persistManualTheme("dark", brokenStorage);
    assert.equal(readStoredManualTheme(brokenStorage), null);
    runPrePaintScript({ storage: brokenStorage, systemDark: true, doc });
  });
});

test("rapid Light -> Dark click serializes preference saves and never reverts Dark back to Light", async () => {
  const executed = [];
  const applied = [];
  let releaseFirst;
  let releaseSecond;

  const queue = createPreferenceSaveQueue(
    async (prefs) => {
      executed.push(prefs.theme);
      if (executed.length === 1) {
        await new Promise((resolve) => {
          releaseFirst = resolve;
        });
      } else {
        await new Promise((resolve) => {
          releaseSecond = resolve;
        });
      }
      return { preferences: { theme: prefs.theme } };
    },
    (res) => {
      applied.push(res.preferences.theme);
    }
  );

  // User clicks Light, then clicks Dark while Light save is still in flight
  const p1 = queue.enqueue({ theme: "light" });
  const p2 = queue.enqueue({ theme: "dark" });

  // Only Request #1 ("light") should be in flight right now
  await Promise.resolve();
  assert.deepEqual(executed, ["light"]);

  // Release slow Request #1 ("light") -> MUST NOT trigger onLatestResult ("light" must NOT overwrite "dark"!)
  releaseFirst();
  await p1;
  assert.deepEqual(applied, []);

  // Wait microtask for Request #2 ("dark") to begin
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(executed, ["light", "dark"]);

  releaseSecond();
  await p2;
  assert.deepEqual(applied, ["dark"]);
});

test("coalesces intermediate toggles while a slow preference save is in flight", async () => {
  const executed = [];
  const applied = [];
  let releaseFirst;

  const queue = createPreferenceSaveQueue(
    async (prefs) => {
      executed.push(prefs.theme);
      if (executed.length === 1) {
        await new Promise((resolve) => {
          releaseFirst = resolve;
        });
      }
      return { preferences: { theme: prefs.theme } };
    },
    (res) => applied.push(res.preferences.theme)
  );

  const p1 = queue.enqueue({ theme: "light" });
  const p2 = queue.enqueue({ theme: "dark" });
  const p3 = queue.enqueue({ theme: "light" });
  const p4 = queue.enqueue({ theme: "dark" });

  await Promise.resolve();
  releaseFirst();
  await Promise.all([p1, p2, p3, p4]);

  // First ("light") + final coalesced ("dark") only; intermediate states don't race DB
  assert.deepEqual(executed, ["light", "dark"]);
  assert.deepEqual(applied, ["dark"]);
});

test("applyThemeToDocument coordinates atomic theme-switching guard on theme transitions", () => {
  const storage = createMockStorage();
  const doc = createMockDocument(false);

  // Switching Light -> Dark triggers .dark cleanly
  persistManualTheme("dark", storage);
  applyThemeToDocument("dark", doc);
  assert.equal(doc.documentElement.classList.contains("dark"), true);
  assert.equal(doc.documentElement.classList.contains("theme-switching"), false);
  assert.equal(doc.documentElement.dataset.theme, "dark");

  // Switching Dark -> Light clears .dark cleanly
  persistManualTheme("light", storage);
  applyThemeToDocument("light", doc);
  assert.equal(doc.documentElement.classList.contains("dark"), false);
  assert.equal(doc.documentElement.classList.contains("theme-switching"), false);
  assert.equal(doc.documentElement.dataset.theme, "light");
});
