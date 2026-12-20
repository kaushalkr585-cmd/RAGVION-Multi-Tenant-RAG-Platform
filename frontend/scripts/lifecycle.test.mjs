import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import ts from "typescript";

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

// Install clean mock browser globals before importing api.ts and cache helpers
globalThis.window = {
  sessionStorage: createMemoryStorage(),
  localStorage: createMemoryStorage(),
};

const apiSource = await readFile(new URL("../src/lib/api.ts", import.meta.url), "utf8");
const patchedApiSource = apiSource
  .replace('import { reconcileEvaluationSnapshot } from "./evaluationSync";', "const reconcileEvaluationSnapshot = (p, s) => s;")
  .replace('import { normalizeKnowledgeMode } from "./knowledgeMode";', "const normalizeKnowledgeMode = (m) => m;")
  .replace('import { type IngestionProgressEvent, parseSseProgressChunk } from "./uploadProgress";', "type IngestionProgressEvent = Record<string, unknown>; const parseSseProgressChunk = (b: string) => ({ events: [] as IngestionProgressEvent[], remainder: b });");
const compiledApi = ts.transpileModule(patchedApiSource, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText;
const apiMod = await import(
  `data:text/javascript;base64,${Buffer.from(compiledApi).toString("base64")}`
);

const cacheSource = await readFile(
  new URL("../src/lib/conversationCache.ts", import.meta.url),
  "utf8"
);
let listFetchCalls = 0;
let listFetchHandler = async () => [];
globalThis.__ragvionTestListConversations = async (wsId, _search, archived) => {
  listFetchCalls += 1;
  return listFetchHandler(wsId, archived);
};
const patchedCacheSource = cacheSource.replace(
  'import { getConversation, getConversationMessages, listConversations } from "@/lib/api";',
  "const getConversation = async () => null; const getConversationMessages = async () => []; const listConversations = (...a) => globalThis.__ragvionTestListConversations(...a);"
);
const compiledCache = ts.transpileModule(patchedCacheSource, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText;
const cacheMod = await import(
  `data:text/javascript;base64,${Buffer.from(compiledCache).toString("base64")}`
);

const {
  hasClientSessionHint,
  setAuthSessionHint,
  setStoredTokens,
  clearStoredTokens,
} = apiMod;
const {
  areSessionListsEqual,
  conversationCache,
  mapConversationRow,
  mergeConversationMetadataList,
  readBootstrapSnapshot,
  resolveSidebarDisplayMode,
  writeBootstrapSnapshot,
} = cacheMod;

test("hasClientSessionHint detects sessionStorage access token, refresh token, and HttpOnly cookie hint", () => {
  window.sessionStorage.clear();
  window.localStorage.clear();
  assert.equal(hasClientSessionHint(), false);

  setStoredTokens("jwt-access-only", null);
  assert.equal(hasClientSessionHint(), true);
  clearStoredTokens();
  assert.equal(hasClientSessionHint(), false);

  setStoredTokens(null, "refresh-token-123");
  assert.equal(hasClientSessionHint(), true);
  clearStoredTokens();
  assert.equal(hasClientSessionHint(), false);

  setAuthSessionHint(true);
  assert.equal(hasClientSessionHint(), true);
  clearStoredTokens();
  assert.equal(hasClientSessionHint(), false);
});

test("mergeConversationMetadataList prevents duplicates, preserves optimistic chats, and keeps partition separation", () => {
  const existing = [
    { id: "pending-1", workspaceId: "ws1", title: "Draft prompt", updatedAt: "2026-12-15T00:10:00Z", isArchived: false },
    { id: "c1", workspaceId: "ws1", title: "Old title", updatedAt: "2026-12-14T12:00:00Z", isArchived: false },
    { id: "c2", workspaceId: "ws1", title: "Was archived", updatedAt: "2026-12-14T10:00:00Z", isArchived: true },
  ];
  const incomingRecent = [
    mapConversationRow({ id: "c1", workspace_id: "ws1", title: "New title", updated_at: "2026-12-15T00:05:00Z", message_count: 4 }, false),
    mapConversationRow({ id: "c2", workspace_id: "ws1", title: "Was archived", updated_at: "2026-12-15T00:06:00Z", message_count: 2 }, false),
  ];

  const merged = mergeConversationMetadataList(existing, incomingRecent, "recent");
  assert.deepEqual(
    merged.map((s) => `${s.id}:${Boolean(s.isArchived)}`),
    ["pending-1:false", "c1:false", "c2:false"]
  );
  assert.equal(merged.find((s) => s.id === "c1").title, "New title");
  assert.equal(areSessionListsEqual(merged, [...merged]), true);
});

test("resolveSidebarDisplayMode never flashes skeletons over populated sessions or empty state during auth loading", () => {
  // Populated sidebar NEVER shows skeletons even during background init/refresh
  assert.equal(
    resolveSidebarDisplayMode({
      authStatus: "loading",
      conversationInitStatus: "initializing",
      sessionCount: 5,
    }),
    "sessions"
  );
  assert.equal(
    resolveSidebarDisplayMode({
      authStatus: "authenticated",
      conversationInitStatus: "initializing",
      sessionCount: 5,
    }),
    "sessions"
  );

  // Empty sidebar during auth loading shows skeleton, never empty/guest copy
  assert.equal(
    resolveSidebarDisplayMode({
      authStatus: "loading",
      conversationInitStatus: "idle",
      sessionCount: 0,
    }),
    "skeleton"
  );

  // Authenticated cold initialization shows skeleton
  assert.equal(
    resolveSidebarDisplayMode({
      authStatus: "authenticated",
      conversationInitStatus: "initializing",
      sessionCount: 0,
    }),
    "skeleton"
  );

  // Init failure shows error retry state
  assert.equal(
    resolveSidebarDisplayMode({
      authStatus: "authenticated",
      conversationInitStatus: "error",
      sessionCount: 0,
    }),
    "error"
  );

  // Confirmed guest or empty workspace shows clean empty state
  assert.equal(
    resolveSidebarDisplayMode({
      authStatus: "unauthenticated",
      conversationInitStatus: "idle",
      sessionCount: 0,
    }),
    "empty"
  );
});

test("conversationCache deduplicates concurrent partition fetches and respects warm snapshot TTL", async () => {
  conversationCache.clearAll();
  listFetchCalls = 0;
  listFetchHandler = async () => {
    await new Promise((r) => setTimeout(r, 15));
    return [{ id: "c1", workspace_id: "ws1", title: "Hi", updated_at: "2026-12-15T00:00:00Z", message_count: 1 }];
  };

  const [r1, r2] = await Promise.all([
    conversationCache.loadConversationPartition({ userId: "u1", workspaceId: "ws1", archived: false }),
    conversationCache.loadConversationPartition({ userId: "u1", workspaceId: "ws1", archived: false }),
  ]);
  assert.equal(listFetchCalls, 1);
  assert.equal(r1.length, 1);
  assert.equal(r2[0].id, "c1");

  const staleSeed = conversationCache.setConversationList("u1", "ws1", r1, {
    recentLoaded: true,
    fetchedAt: 0,
  });
  assert.equal(conversationCache.isListFresh(staleSeed), false);

  const freshEntry = conversationCache.setConversationList("u1", "ws1", r1, {
    recentLoaded: true,
    updateTimestamp: true,
  });
  assert.equal(conversationCache.isListFresh(freshEntry), true);

  writeBootstrapSnapshot({
    userId: "u1",
    workspaceId: "ws1",
    workspaces: [{ id: "ws1", name: "Main" }],
    sessions: r1,
    cachedAt: Date.now(),
  });
  const snap = readBootstrapSnapshot();
  assert.equal(snap.workspaces.length, 1);
  assert.equal(snap.sessions[0].id, "c1");
});

test("RagvionHomeClient strictly decouples auth init, conversation init, and background refresh", async () => {
  const homeSrc = await readFile(
    new URL("../src/app/RagvionHomeClient.tsx", import.meta.url),
    "utf8"
  );
  // Auth bootstrap runs independently and never depends on setTheme, loadWorkspaceData, or activeSessionId
  assert.match(homeSrc, /bootstrapAuth\(\);\s*return \(\) => \{\s*mounted = false;\s*\};\s*\}, \[applyResolvedProfile\]\);/);
  // Conversations init depends strictly on authStatus, user_id, and activeWorkspaceId
  assert.match(homeSrc, /syncWorkspaceConversations\(wsId, userId, \{ mode: "init" \}\)/);
  assert.match(homeSrc, /syncWorkspaceConversations\(wsId, userId, \{ mode: "background" \}\)/);
  // Background refresh does not trigger skeleton loading state
  assert.match(homeSrc, /conversationsLoading=\{conversationInitStatus === "initializing" && sessions\.length === 0\}/);
});

test("refreshAccessSession clears stale session hint on 403 CSRF rejection instead of throwing temporary error", async () => {
  window.sessionStorage.clear();
  window.localStorage.clear();
  setAuthSessionHint(true);
  assert.equal(hasClientSessionHint(), true);

  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (url) => {
    if (String(url).endsWith("/auth/refresh")) {
      return new Response(JSON.stringify({ detail: "Invalid or missing CSRF token." }), {
        status: 403,
        headers: { "Content-Type": "application/json" },
      });
    }
    return new Response(JSON.stringify({ detail: "Authentication required." }), {
      status: 401,
      headers: { "Content-Type": "application/json" },
    });
  };
  try {
    await assert.rejects(() => apiMod.fetchAccountProfile(), (err) => err.status === 401);
    assert.equal(hasClientSessionHint(), false);
  } finally {
    globalThis.fetch = originalFetch;
  }
});
