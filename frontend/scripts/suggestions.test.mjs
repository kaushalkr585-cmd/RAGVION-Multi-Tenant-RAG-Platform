import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import ts from "typescript";

const source = await readFile(new URL("../src/lib/suggestions.ts", import.meta.url), "utf8");
const compiled = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText;
const suggestionsMod = await import(
  `data:text/javascript;base64,${Buffer.from(compiled).toString("base64")}`
);

const {
  EMPTY_SUGGESTION_POOL,
  EMPTY_SUGGESTION_ROTATION_COUNT,
  getEmptyStateSuggestions,
  computeDocumentCollectionFingerprint,
  readCachedDocumentSuggestions,
  writeCachedDocumentSuggestions,
  clearCachedDocumentSuggestionsForScope,
  buildFallbackDocumentSuggestions,
  filterActionableFollowUps,
  isConversationalFollowUp,
  isDocumentProcessingStatus,
  resolveFollowUpAction,
} = suggestionsMod;

function installMockSessionStorage() {
  const store = new Map();
  globalThis.window = {
    sessionStorage: {
      getItem: (k) => (store.has(k) ? store.get(k) : null),
      setItem: (k, v) => store.set(k, String(v)),
      removeItem: (k) => store.delete(k),
    },
  };
  return () => {
    delete globalThis.window;
  };
}

test("empty-state pool defines 3 categories and 9 exact starter prompts", () => {
  assert.equal(EMPTY_SUGGESTION_POOL.length, 9);
  const categories = new Set(EMPTY_SUGGESTION_POOL.map((item) => item.category));
  assert.deepEqual([...categories].sort(), ["ai", "rag", "ragvion"]);
});

test("each empty-state rotation returns 4 balanced chips spanning all 3 categories", () => {
  assert.ok(EMPTY_SUGGESTION_ROTATION_COUNT >= 4);
  const seenSignatures = [];

  for (let i = 0; i < EMPTY_SUGGESTION_ROTATION_COUNT; i++) {
    const batch = getEmptyStateSuggestions(i);
    assert.equal(batch.length, 4);
    const ids = new Set(batch.map((b) => b.id));
    assert.equal(ids.size, 4, "rotation batch should not contain duplicate items");
    const categories = new Set(batch.map((b) => b.category));
    assert.equal(categories.size, 3, "every 4-chip rotation must span all 3 categories");
    seenSignatures.push(batch.map((b) => b.id).join(","));
  }

  for (let i = 0; i < seenSignatures.length - 1; i++) {
    assert.notEqual(seenSignatures[i], seenSignatures[i + 1]);
  }
  assert.equal(
    getEmptyStateSuggestions(EMPTY_SUGGESTION_ROTATION_COUNT).map((x) => x.id).join(","),
    seenSignatures[0]
  );
});

test("document collection fingerprint is order-independent and reacts to mutations", () => {
  assert.equal(computeDocumentCollectionFingerprint([]), "empty");

  const docA = {
    id: "doc-a",
    workspaceId: "ws-1",
    filename: "paper_a.pdf",
    fileSizeBytes: 12000,
    totalChunks: 14,
    strategy: "recursive",
    createdAt: "2026-01-01T00:00:00Z",
  };
  const docB = {
    id: "doc-b",
    workspaceId: "ws-1",
    filename: "metrics_b.csv",
    fileSizeBytes: 4200,
    totalChunks: 6,
    strategy: "recursive",
    createdAt: "2026-01-01T00:01:00Z",
  };

  const fpAB = computeDocumentCollectionFingerprint([docA, docB], 4);
  const fpBA = computeDocumentCollectionFingerprint([docB, docA], 4);
  assert.equal(fpAB, fpBA);

  const fpOnlyA = computeDocumentCollectionFingerprint([docA], 4);
  const fpRechunkedA = computeDocumentCollectionFingerprint(
    [{ ...docA, strategy: "semantic", totalChunks: 19 }],
    4
  );
  assert.notEqual(fpAB, fpOnlyA);
  assert.notEqual(fpOnlyA, fpRechunkedA);
});

test("document suggestion cache respects scope isolation and ignores errors", () => {
  const restore = installMockSessionStorage();
  try {
    const scopeA = "auth:userA:ws1";
    const scopeB = "auth:userB:ws1";
    const fp = "docs:1:c4:abcd1234";

    writeCachedDocumentSuggestions(scopeA, fp, {
      state: "ready",
      fingerprint: "srv-fp-1",
      document_count: 1,
      cached: false,
      suggestions: ["What metrics appear in paper_a.pdf?"],
    });

    const hitA = readCachedDocumentSuggestions(scopeA, fp);
    assert.ok(hitA);
    assert.equal(hitA.cached, true);
    assert.deepEqual(hitA.suggestions, ["What metrics appear in paper_a.pdf?"]);

    assert.equal(readCachedDocumentSuggestions(scopeB, fp), null);

    // Errors must never overwrite or enter the cache
    writeCachedDocumentSuggestions(scopeB, fp, {
      state: "error",
      fingerprint: "srv-err",
      document_count: 1,
      cached: false,
      suggestions: ["Fallback question?"],
      error: "timeout",
    });
    assert.equal(readCachedDocumentSuggestions(scopeB, fp), null);

    clearCachedDocumentSuggestionsForScope(scopeA);
    assert.equal(readCachedDocumentSuggestions(scopeA, fp), null);
  } finally {
    restore();
  }
});

test("status detection and metadata fallbacks handle single and multi-doc collections", () => {
  assert.equal(isDocumentProcessingStatus("extracting"), true);
  assert.equal(isDocumentProcessingStatus("completed"), false);
  assert.equal(isDocumentProcessingStatus("failed"), false);

  const single = buildFallbackDocumentSuggestions([{ filename: "alpha.pdf" }]);
  assert.equal(single.length, 4);
  assert.ok(single.every((s) => s.includes("alpha.pdf")));

  const multi = buildFallbackDocumentSuggestions([
    { filename: "alpha.pdf" },
    { filename: "beta.pdf" },
  ]);
  assert.equal(multi.length, 4);
  assert.ok(multi[0].includes("alpha.pdf") && multi[0].includes("beta.pdf"));
});

test("filterActionableFollowUps strips legacy conversational questions, duplicates, guest Drive, and caps at 3", () => {
  const mixed = [
    "What can I help you with today?",
    "Do you need help with a specific code snippet?",
    "Connect Google Drive",
    "Upload a document",
    "Summarize document",
    "Extract key insights",
    "Generate FAQs",
    "Generate a structured report",
  ];

  // Guest with no docs: Drive removed, conversational removed, max 3
  assert.deepEqual(
    filterActionableFollowUps(mixed, { isGuest: true, hasDocuments: false }),
    ["Upload a document", "Summarize document", "Extract key insights"]
  );

  // Authenticated with active doc and prior Summarize request
  assert.deepEqual(
    filterActionableFollowUps(mixed, {
      isGuest: false,
      hasDocuments: true,
      priorUserMessages: ["Summarize document"],
      completedActions: ["Extract key insights"],
    }),
    ["Connect Google Drive", "Generate FAQs", "Generate a structured report"]
  );

  // Legacy-only list yields zero suggestions
  assert.deepEqual(
    filterActionableFollowUps([
      "What topic would you like to explore first?",
      "Is there a particular task you'd like to start?",
    ]),
    []
  );
  assert.equal(isConversationalFollowUp("What can I help you with today?"), true);
  assert.equal(isConversationalFollowUp("Generate code example"), false);
});

test("resolveFollowUpAction routes workspace actions directly and expands task prompts", () => {
  assert.deepEqual(resolveFollowUpAction("Upload a document"), { kind: "upload" });
  assert.deepEqual(resolveFollowUpAction("Connect Google Drive"), { kind: "connect_drive" });
  assert.deepEqual(resolveFollowUpAction("Explore workspace"), { kind: "explore_workspace" });

  const summarize = resolveFollowUpAction("Summarize document", {
    hasDocuments: true,
    documentCount: 1,
    documentNames: ["report.pdf"],
  });
  assert.equal(summarize.kind, "prompt");
  assert.match(summarize.prompt, /report\.pdf/);

  const compare = resolveFollowUpAction("Compare documents", {
    hasDocuments: true,
    documentCount: 2,
  });
  assert.equal(compare.kind, "prompt");
  assert.match(compare.prompt, /structured table/i);

  const code = resolveFollowUpAction("Generate code example");
  assert.equal(code.kind, "prompt");
  assert.match(code.prompt, /code example/i);
});

test("UnifiedAskView centers mobile scroll-to-bottom button via flex wrapper without competing transform", async () => {
  const askSrc = await readFile(
    new URL("../src/components/UnifiedAskView.tsx", import.meta.url),
    "utf8"
  );
  assert.match(
    askSrc,
    /data-scroll-to-bottom-wrapper="mobile"\s+className="pointer-events-none absolute inset-x-0 bottom-3 z-10 flex justify-center md:hidden"/
  );
  assert.doesNotMatch(
    askSrc,
    /ragvion-popover-enter[^\n]*-translate-x-1\/2/
  );
});
