import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import ts from "typescript";

function transpile(source) {
  return ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
  }).outputText;
}

const kmSource = await readFile(new URL("../src/lib/knowledgeMode.ts", import.meta.url), "utf8");
const kmMod = await import(`data:text/javascript;base64,${Buffer.from(transpile(kmSource)).toString("base64")}`);

const {
  KNOWLEDGE_MODE_STORAGE_KEY,
  knowledgeModeTraceLabel,
  normalizeKnowledgeMode,
  persistKnowledgeMode,
  readStoredKnowledgeMode,
  resolveBootstrappedKnowledgeMode,
} = kmMod;

const themeSource = await readFile(new URL("../src/lib/theme.ts", import.meta.url), "utf8");
const themeMod = await import(`data:text/javascript;base64,${Buffer.from(transpile(themeSource)).toString("base64")}`);
const { createPreferenceSaveQueue } = themeMod;

function createMemoryStorage(initial = {}) {
  const map = new Map(Object.entries(initial));
  return {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => map.set(k, String(v)),
  };
}

test("normalizes canonical and alias knowledge modes consistently", () => {
  assert.equal(normalizeKnowledgeMode("strict_document"), "strict_document");
  assert.equal(normalizeKnowledgeMode("STRICT_DOCUMENT"), "strict_document");
  assert.equal(normalizeKnowledgeMode("hybrid_knowledge"), "hybrid_knowledge");
  assert.equal(normalizeKnowledgeMode("hybrid"), "hybrid_knowledge");
  assert.equal(normalizeKnowledgeMode("HYBRID"), "hybrid_knowledge");
  assert.equal(normalizeKnowledgeMode("general_ai"), "general_ai");
  assert.equal(normalizeKnowledgeMode("GENERAL_AI"), "general_ai");
  assert.equal(normalizeKnowledgeMode("unknown", "hybrid_knowledge"), "hybrid_knowledge");

  assert.equal(knowledgeModeTraceLabel("strict_document"), "STRICT_DOCUMENT");
  assert.equal(knowledgeModeTraceLabel("hybrid_knowledge"), "HYBRID");
  assert.equal(knowledgeModeTraceLabel("general_ai"), "GENERAL_AI");
});

test("persists and restores manual knowledge mode cleanly across refreshes", () => {
  const storage = createMemoryStorage();
  assert.equal(readStoredKnowledgeMode(storage), null);

  persistKnowledgeMode("general_ai", storage);
  assert.equal(storage.getItem(KNOWLEDGE_MODE_STORAGE_KEY), "general_ai");
  assert.equal(readStoredKnowledgeMode(storage), "general_ai");

  persistKnowledgeMode("strict_document", storage);
  assert.equal(readStoredKnowledgeMode(storage), "strict_document");
});

test("bootstrap resolution never overwrites a user selection made before profile finishes loading", () => {
  assert.equal(
    resolveBootstrappedKnowledgeMode({
      profileMode: "hybrid_knowledge",
      storedMode: "hybrid_knowledge",
      currentMode: "general_ai",
      hasLocalUserOverride: true,
      isSignedIn: true,
    }),
    "general_ai"
  );

  assert.equal(
    resolveBootstrappedKnowledgeMode({
      profileMode: "strict_document",
      storedMode: null,
      currentMode: "hybrid_knowledge",
      hasLocalUserOverride: false,
      isSignedIn: true,
    }),
    "strict_document"
  );
});

test("preference save queue drops stale older knowledge_mode completions when user clicks rapidly", async () => {
  let resolveFirst;
  let seqSeen = 0;
  const applied = [];
  const queue = createPreferenceSaveQueue(
    (prefs, seq) => {
      seqSeen = seq;
      if (seq === 1) {
        return new Promise((res) => {
          resolveFirst = () => res({ preferences: prefs });
        });
      }
      return Promise.resolve({ preferences: prefs });
    },
    (result) => {
      applied.push(result.preferences.knowledge_mode);
    }
  );

  const p1 = queue.enqueue({ knowledge_mode: "strict_document" });
  const p2 = queue.enqueue({ knowledge_mode: "general_ai" });
  assert.equal(seqSeen, 1);
  resolveFirst();
  await Promise.all([p1, p2]);
  assert.deepEqual(applied, ["general_ai"]);
});
