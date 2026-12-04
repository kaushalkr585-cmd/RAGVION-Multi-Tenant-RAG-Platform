import { ChatThreadItem } from "@/lib/types";
import { getConversation, getConversationMessages } from "@/lib/api";

export const INITIAL_MESSAGE_PAGE_SIZE = 50;
export const OLDER_MESSAGE_PAGE_SIZE = 50;
export const MAX_CACHED_THREADS = 30;
export const THREAD_FRESH_TTL_MS = 30_000;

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

interface InFlightThreadLoad {
  promise: Promise<CachedConversationThread>;
  hasActiveConsumer: boolean;
  controller: AbortController;
}

class ConversationCacheStore {
  private threads = new Map<string, CachedConversationThread>();
  private scrollStates = new Map<string, ConversationScrollState>();
  private inFlightLoads = new Map<string, InFlightThreadLoad>();

  private key(userId: string, conversationId: string): string {
    return `${userId || "guest"}:${conversationId}`;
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
}

export const conversationCache = new ConversationCacheStore();
