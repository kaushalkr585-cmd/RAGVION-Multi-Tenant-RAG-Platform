import { ChatSession, ChatThreadItem, WorkspaceItem } from "@/lib/types";
import { getConversation, getConversationMessages, listConversations } from "@/lib/api";

export const INITIAL_MESSAGE_PAGE_SIZE = 50;
export const OLDER_MESSAGE_PAGE_SIZE = 50;
export const MAX_CACHED_THREADS = 30;
export const THREAD_FRESH_TTL_MS = 30_000;
export const LIST_FRESH_TTL_MS = 30_000;
export const BOOTSTRAP_SNAPSHOT_KEY = "ragvion:bootstrap-snapshot:v1";
const BOOTSTRAP_SNAPSHOT_MAX_AGE_MS = 12 * 60 * 60 * 1000;
const EMPTY_MESSAGES: ChatThreadItem[] = [];

export type ConversationInitStatus = "idle" | "initializing" | "ready" | "error";
export type ConversationRefreshStatus = "idle" | "refreshing" | "error";
export type AuthInitStatus = "loading" | "authenticated" | "unauthenticated" | "error";

export interface ConversationScrollState {
  scrollTop: number | null;
  isAtBottom: boolean;
}

export interface CachedConversationThread {
  conversationId: string;
  userId: string;
  details: any | null;
  messages: ChatThreadItem[];
  hasMoreOlder: boolean;
  oldestMessageId: string | null;
  knownMessageCount?: number;
  fetchedAt: number;
}

export interface CachedConversationList {
  userId: string;
  workspaceId: string;
  sessions: ChatSession[];
  recentLoaded: boolean;
  archivedLoaded: boolean;
  fetchedAt: number;
}

export interface BootstrapSnapshot {
  userId: string;
  workspaceId: string;
  workspaces: WorkspaceItem[];
  sessions: ChatSession[];
  cachedAt: number;
}

interface InFlightThreadLoad {
  promise: Promise<CachedConversationThread>;
  hasActiveConsumer: boolean;
  controller: AbortController;
}

interface InFlightListLoad {
  promise: Promise<ChatSession[]>;
}

export function mapConversationRow(row: any, archivedFallback = false): ChatSession {
  return {
    id: row.id,
    workspaceId: row.workspace_id,
    title: row.title,
    messages: EMPTY_MESSAGES,
    updatedAt: row.updated_at,
    messageCount: row.message_count,
    isPinned: Boolean(row.is_pinned),
    isUnread: Boolean(row.is_unread),
    isArchived: archivedFallback || Boolean(row.is_archived),
    pinnedAt: row.pinned_at || null,
  };
}

export function isOptimisticConversationId(id: string): boolean {
  return id.startsWith("pending-") || id.startsWith("temp-");
}

/**
 * Safely merge fetched recent or archived conversations without wiping populated state,
 * duplicating records across archive transitions, or dropping optimistic threads.
 */
export function mergeConversationMetadataList(
  existing: ChatSession[],
  incoming: ChatSession[],
  partition: "recent" | "archived"
): ChatSession[] {
  const isArchivedPartition = partition === "archived";
  const incomingById = new Map(incoming.map((row) => [row.id, row]));

  const preservedOtherPartition = existing.filter((item) => {
    if (incomingById.has(item.id)) return false;
    if (isOptimisticConversationId(item.id)) return !isArchivedPartition;
    return isArchivedPartition ? !item.isArchived : Boolean(item.isArchived);
  });

  const merged = isArchivedPartition
    ? [...preservedOtherPartition, ...incoming]
    : [...preservedOtherPartition, ...incoming];

  // Deduplicate by id cleanly while preserving latest order.
  const seen = new Set<string>();
  const deduped: ChatSession[] = [];
  for (const item of merged) {
    if (seen.has(item.id)) continue;
    seen.add(item.id);
    deduped.push(item);
  }
  return deduped;
}

export function areSessionListsEqual(left: ChatSession[], right: ChatSession[]): boolean {
  if (left === right) return true;
  if (left.length !== right.length) return false;
  for (let i = 0; i < left.length; i += 1) {
    const a = left[i];
    const b = right[i];
    if (
      a.id !== b.id ||
      a.workspaceId !== b.workspaceId ||
      a.title !== b.title ||
      a.updatedAt !== b.updatedAt ||
      a.messageCount !== b.messageCount ||
      a.isPinned !== b.isPinned ||
      a.isUnread !== b.isUnread ||
      a.isArchived !== b.isArchived ||
      a.pinnedAt !== b.pinnedAt
    ) {
      return false;
    }
  }
  return true;
}

/**
 * Single source of truth for Sidebar skeleton visibility.
 * Ensures background refreshes never replace populated rows with loading skeletons,
 * and authentication loading never prematurely flashes empty/guest messaging.
 */
export function resolveSidebarDisplayMode(params: {
  authStatus: AuthInitStatus;
  conversationInitStatus: ConversationInitStatus;
  sessionCount: number;
}): "sessions" | "skeleton" | "error" | "empty" {
  const { authStatus, conversationInitStatus, sessionCount } = params;
  if (sessionCount > 0) return "sessions";
  if (authStatus === "loading") return "skeleton";
  if (authStatus === "authenticated" && conversationInitStatus === "initializing") {
    return "skeleton";
  }
  if (authStatus === "authenticated" && conversationInitStatus === "error") {
    return "error";
  }
  return "empty";
}

export function readBootstrapSnapshot(): BootstrapSnapshot | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(BOOTSTRAP_SNAPSHOT_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as BootstrapSnapshot;
    if (!parsed?.userId || !Array.isArray(parsed.sessions)) return null;
    if (Date.now() - Number(parsed.cachedAt || 0) > BOOTSTRAP_SNAPSHOT_MAX_AGE_MS) return null;
    return {
      userId: parsed.userId,
      workspaceId: parsed.workspaceId || "",
      workspaces: Array.isArray(parsed.workspaces) ? parsed.workspaces : [],
      sessions: parsed.sessions,
      cachedAt: Number(parsed.cachedAt || 0),
    };
  } catch {
    return null;
  }
}

export function writeBootstrapSnapshot(snapshot: BootstrapSnapshot | null): void {
  if (typeof window === "undefined") return;
  try {
    if (!snapshot) {
      window.localStorage.removeItem(BOOTSTRAP_SNAPSHOT_KEY);
      return;
    }
    const compactSessions = snapshot.sessions.slice(0, 80).map((s) => ({
      ...s,
      messages: EMPTY_MESSAGES,
    }));
    window.localStorage.setItem(
      BOOTSTRAP_SNAPSHOT_KEY,
      JSON.stringify({
        userId: snapshot.userId,
        workspaceId: snapshot.workspaceId,
        workspaces: snapshot.workspaces || [],
        sessions: compactSessions,
        cachedAt: Date.now(),
      })
    );
  } catch {
    // Ignore quota or private-mode storage errors.
  }
}

class ConversationCacheStore {
  private threads = new Map<string, CachedConversationThread>();
  private scrollStates = new Map<string, ConversationScrollState>();
  private inFlightLoads = new Map<string, InFlightThreadLoad>();
  private conversationLists = new Map<string, CachedConversationList>();
  private inFlightListLoads = new Map<string, InFlightListLoad>();

  private key(userId: string, conversationId: string): string {
    return `${userId || "guest"}:${conversationId}`;
  }

  private listKey(userId: string, workspaceId: string): string {
    return `${userId}:${workspaceId || "default"}`;
  }

  getConversationList(userId: string, workspaceId: string): CachedConversationList | null {
    if (!userId || !workspaceId) return null;
    return this.conversationLists.get(this.listKey(userId, workspaceId)) || null;
  }

  isListFresh(entry: CachedConversationList | null): boolean {
    if (!entry || !entry.recentLoaded) return false;
    return Date.now() - entry.fetchedAt < LIST_FRESH_TTL_MS;
  }

  setConversationList(
    userId: string,
    workspaceId: string,
    sessions: ChatSession[],
    options: { recentLoaded?: boolean; archivedLoaded?: boolean; updateTimestamp?: boolean; fetchedAt?: number } = {}
  ): CachedConversationList {
    const k = this.listKey(userId, workspaceId);
    const existing = this.conversationLists.get(k);
    const compactSessions = sessions.map((s) => ({ ...s, messages: EMPTY_MESSAGES }));
    const next: CachedConversationList = {
      userId,
      workspaceId,
      sessions: compactSessions,
      recentLoaded: options.recentLoaded ?? existing?.recentLoaded ?? false,
      archivedLoaded: options.archivedLoaded ?? existing?.archivedLoaded ?? false,
      fetchedAt:
        options.fetchedAt !== undefined
          ? options.fetchedAt
          : options.updateTimestamp
            ? Date.now()
            : (existing?.fetchedAt ?? Date.now()),
    };
    this.conversationLists.set(k, next);
    return next;
  }

  async loadConversationPartition(params: {
    userId: string;
    workspaceId: string;
    archived: boolean;
  }): Promise<ChatSession[]> {
    const { userId, workspaceId, archived } = params;
    const reqKey = `${userId}:${workspaceId}:${archived ? "archived" : "recent"}`;
    const existingInFlight = this.inFlightListLoads.get(reqKey);
    if (existingInFlight) {
      return existingInFlight.promise;
    }

    let activePromise!: Promise<ChatSession[]>;
    activePromise = (async () => {
      try {
        const rows = await listConversations(workspaceId, undefined, archived);
        return rows.map((row) => mapConversationRow(row, archived));
      } finally {
        if (this.inFlightListLoads.get(reqKey)?.promise === activePromise) {
          this.inFlightListLoads.delete(reqKey);
        }
      }
    })();
    this.inFlightListLoads.set(reqKey, { promise: activePromise });
    return activePromise;
  }

  getThread(userId: string, conversationId: string): CachedConversationThread | null {
    const k = this.key(userId, conversationId);
    const entry = this.threads.get(k);
    if (!entry) return null;
    // Touch LRU order
    this.threads.delete(k);
    this.threads.set(k, entry);
    return entry;
  }

  isFresh(entry: CachedConversationThread | null, expectedMessageCount?: number): boolean {
    if (!entry) return false;
    if (
      typeof expectedMessageCount === "number" &&
      expectedMessageCount > entry.messages.length &&
      !entry.hasMoreOlder
    ) {
      return false;
    }
    return Date.now() - entry.fetchedAt < THREAD_FRESH_TTL_MS;
  }

  setThread(userId: string, conversationId: string, entry: CachedConversationThread): CachedConversationThread {
    const k = this.key(userId, conversationId);
    if (this.threads.has(k)) {
      this.threads.delete(k);
    }
    this.threads.set(k, entry);
    while (this.threads.size > MAX_CACHED_THREADS) {
      const oldestKey = this.threads.keys().next().value;
      if (!oldestKey) break;
      this.threads.delete(oldestKey);
    }
    return entry;
  }

  updateMessages(
    userId: string,
    conversationId: string,
    updater: (prev: ChatThreadItem[]) => ChatThreadItem[],
    options?: { hasMoreOlder?: boolean; knownMessageCount?: number; details?: any | null }
  ): ChatThreadItem[] {
    const k = this.key(userId, conversationId);
    const existing = this.threads.get(k);
    const nextMessages = updater(existing?.messages || []);
    const nextEntry: CachedConversationThread = {
      conversationId,
      userId,
      details: options?.details !== undefined ? options.details : (existing?.details ?? null),
      messages: nextMessages,
      hasMoreOlder:
        options?.hasMoreOlder !== undefined
          ? options.hasMoreOlder
          : (existing?.hasMoreOlder ?? false),
      oldestMessageId: nextMessages[0]?.id ?? existing?.oldestMessageId ?? null,
      knownMessageCount: options?.knownMessageCount ?? existing?.knownMessageCount,
      fetchedAt: Date.now(),
    };
    this.setThread(userId, conversationId, nextEntry);
    return nextMessages;
  }

  invalidateThread(userId: string, conversationId: string): void {
    const k = this.key(userId, conversationId);
    this.threads.delete(k);
    this.scrollStates.delete(k);
    const inFlight = this.inFlightLoads.get(k);
    if (inFlight) {
      inFlight.controller.abort();
      this.inFlightLoads.delete(k);
    }
  }

  clearUser(userId: string): void {
    const prefix = `${userId || "guest"}:`;
    for (const [k, inFlight] of this.inFlightLoads.entries()) {
      if (k.startsWith(prefix)) {
        inFlight.controller.abort();
        this.inFlightLoads.delete(k);
      }
    }
    for (const k of [...this.inFlightListLoads.keys()]) {
      if (k.startsWith(prefix)) this.inFlightListLoads.delete(k);
    }
    for (const k of [...this.conversationLists.keys()]) {
      if (k.startsWith(prefix)) this.conversationLists.delete(k);
    }
    for (const k of [...this.threads.keys()]) {
      if (k.startsWith(prefix)) this.threads.delete(k);
    }
    for (const k of [...this.scrollStates.keys()]) {
      if (k.startsWith(prefix)) this.scrollStates.delete(k);
    }
  }

  clearAll(): void {
    for (const inFlight of this.inFlightLoads.values()) {
      inFlight.controller.abort();
    }
    this.inFlightLoads.clear();
    this.inFlightListLoads.clear();
    this.conversationLists.clear();
    this.threads.clear();
    this.scrollStates.clear();
  }

  getScrollState(userId: string, conversationId: string): ConversationScrollState | null {
    return this.scrollStates.get(this.key(userId, conversationId)) || null;
  }

  setScrollState(userId: string, conversationId: string, state: ConversationScrollState): void {
    const k = this.key(userId, conversationId);
    if (this.scrollStates.has(k)) this.scrollStates.delete(k);
    this.scrollStates.set(k, state);
    while (this.scrollStates.size > MAX_CACHED_THREADS * 2) {
      const oldestKey = this.scrollStates.keys().next().value;
      if (!oldestKey) break;
      this.scrollStates.delete(oldestKey);
    }
  }

  async loadThread(params: {
    userId: string;
    conversationId: string;
    needDetails: boolean;
    expectedMessageCount?: number;
    pageSize?: number;
    mapMessages: (raw: any[]) => ChatThreadItem[];
    isPrefetch?: boolean;
  }): Promise<CachedConversationThread> {
    const {
      userId,
      conversationId,
      needDetails,
      expectedMessageCount,
      pageSize = INITIAL_MESSAGE_PAGE_SIZE,
      mapMessages,
      isPrefetch = false,
    } = params;
    const k = this.key(userId, conversationId);

    const existingInFlight = this.inFlightLoads.get(k);
    if (existingInFlight) {
      if (!isPrefetch) existingInFlight.hasActiveConsumer = true;
      return existingInFlight.promise;
    }

    const controller = new AbortController();
    const record: InFlightThreadLoad = {
      controller,
      hasActiveConsumer: !isPrefetch,
      promise: (async () => {
        try {
          const [details, rawMessages] = await Promise.all([
            needDetails ? getConversation(conversationId, controller.signal) : Promise.resolve(null),
            getConversationMessages(conversationId, { limit: pageSize, signal: controller.signal }),
          ]);
          const hydrated = mapMessages(rawMessages);
          const knownTotal = details?.message_count ?? expectedMessageCount;
          const hasMoreOlder =
            rawMessages.length >= pageSize &&
            (typeof knownTotal !== "number" || knownTotal === 0 || knownTotal > hydrated.length);
          const entry: CachedConversationThread = {
            conversationId,
            userId,
            details,
            messages: hydrated,
            hasMoreOlder,
            oldestMessageId: hydrated[0]?.id ?? null,
            knownMessageCount: knownTotal,
            fetchedAt: Date.now(),
          };
          return this.setThread(userId, conversationId, entry);
        } finally {
          if (this.inFlightLoads.get(k)?.controller === controller) {
            this.inFlightLoads.delete(k);
          }
        }
      })(),
    };

    this.inFlightLoads.set(k, record);
    return record.promise;
  }

  abortPrefetchOnly(userId: string, conversationId: string): void {
    const k = this.key(userId, conversationId);
    const inFlight = this.inFlightLoads.get(k);
    if (inFlight && !inFlight.hasActiveConsumer) {
      inFlight.controller.abort();
      this.inFlightLoads.delete(k);
    }
  }

  cancelLoad(userId: string, conversationId: string): void {
    const k = this.key(userId, conversationId);
    const inFlight = this.inFlightLoads.get(k);
    if (inFlight) {
      inFlight.controller.abort();
      this.inFlightLoads.delete(k);
    }
  }

  subscribeStaleRefresh(params: {
    userId: string;
    workspaceId: string;
    onStale: () => void;
  }): () => void {
    if (typeof document === "undefined") return () => {};
    const { userId, workspaceId, onStale } = params;
    const onVisibilityChange = () => {
      if (document.visibilityState !== "visible") return;
      const cached = this.getConversationList(userId, workspaceId);
      if (!this.isListFresh(cached)) {
        onStale();
      }
    };
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }
}

export const conversationCache = new ConversationCacheStore();
