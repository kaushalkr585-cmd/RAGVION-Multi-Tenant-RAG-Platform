import { watchEvaluationRun } from "./api";
import { reconcileEvaluationSnapshot } from "./evaluationSync";
import type { BenchmarkRunResponse } from "./types";

const STOP_WATCH_STATUSES = new Set<string>([
  "completed",
  "partially_completed",
  "failed",
  "cancelled",
  "paused",
]);

export interface EvaluationWatcherState {
  runId: string | null;
  snapshot: BenchmarkRunResponse | null;
  isWatching: boolean;
  error: string | null;
}

type WatcherListener = (state: EvaluationWatcherState) => void;
type WatchFn = typeof watchEvaluationRun;

/**
 * Module-scoped evaluation run watcher decoupled from React component mount,
 * route transitions, browser tab visibility, and window focus lifecycle.
 *
 * Unsubscribing a UI component only detaches UI listeners; it never aborts,
 * pauses, or cancels the backend evaluation run.
 */
export class EvaluationWatchManager {
  private runId: string | null = null;
  private snapshot: BenchmarkRunResponse | null = null;
  private isWatching = false;
  private error: string | null = null;
  private controller: AbortController | null = null;
  private listeners = new Set<WatcherListener>();
  private readonly watchFn: WatchFn;

  constructor(watchFn: WatchFn = watchEvaluationRun) {
    this.watchFn = watchFn;
  }

  getState(): EvaluationWatcherState {
    return {
      runId: this.runId,
      snapshot: this.snapshot,
      isWatching: this.isWatching,
      error: this.error,
    };
  }

  subscribe(listener: WatcherListener): () => void {
    this.listeners.add(listener);
    listener(this.getState());
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(): void {
    const state = this.getState();
    for (const listener of this.listeners) {
      listener(state);
    }
  }

  reconcileSnapshot(incoming: BenchmarkRunResponse): BenchmarkRunResponse {
    if (this.snapshot && this.snapshot.benchmark_id !== incoming.benchmark_id) {
      return incoming;
    }
    const next = reconcileEvaluationSnapshot(this.snapshot, incoming);
    this.runId = next.benchmark_id;
    this.snapshot = next;
    this.error = null;
    if (next.status && STOP_WATCH_STATUSES.has(next.status)) {
      this.isWatching = false;
      if (this.controller) {
        this.controller.abort();
        this.controller = null;
      }
    }
    this.emit();
    return next;
  }

  startWatch(
    runId: string,
    options?: {
      workspaceId?: string;
      initialSnapshot?: BenchmarkRunResponse | null;
      onSettled?: (finalSnapshot: BenchmarkRunResponse) => Promise<void> | void;
    }
  ): void {
    if (options?.initialSnapshot) {
      if (!this.snapshot || this.snapshot.benchmark_id !== runId) {
        this.snapshot = options.initialSnapshot;
      } else {
        this.snapshot = reconcileEvaluationSnapshot(this.snapshot, options.initialSnapshot);
      }
    }

    if (this.controller && this.runId === runId && this.isWatching) {
      this.emit();
      return;
    }

    if (this.controller) {
      this.controller.abort();
      this.controller = null;
    }

    const controller = new AbortController();
    this.controller = controller;
    this.runId = runId;
    this.error = null;
    const statusNow = this.snapshot?.status;
    if (statusNow && STOP_WATCH_STATUSES.has(statusNow)) {
      this.isWatching = false;
      this.controller = null;
      this.emit();
      return;
    }

    this.isWatching = true;
    this.emit();

    void this.watchFn(
      runId,
      (progress) => {
        if (this.controller !== controller || controller.signal.aborted) return;
        this.snapshot = reconcileEvaluationSnapshot(this.snapshot, progress);
        this.error = null;
        this.emit();
      },
      {
        signal: controller.signal,
        workspaceId: options?.workspaceId,
        initialSnapshot: this.snapshot ?? undefined,
      }
    )
      .then(async (finalReport) => {
        if (this.controller !== controller || controller.signal.aborted) return;
        this.snapshot = reconcileEvaluationSnapshot(this.snapshot, finalReport);
        this.isWatching = false;
        this.error = null;
        this.controller = null;
        this.emit();
        await options?.onSettled?.(this.snapshot);
      })
      .catch((err: any) => {
        if (this.controller !== controller || controller.signal.aborted) return;
        if (err instanceof DOMException && err.name === "AbortError") return;
        this.isWatching = false;
        this.error = err?.message || "Could not reconnect to the evaluation run.";
        this.controller = null;
        this.emit();
      });
  }

  /**
   * Detach the local HTTP watcher stream (used only on sign-out, workspace switch,
   * or explicit pause/cancel settlement — never on React unmount or tab switch).
   */
  stopLocalWatch(clearSnapshot = false): void {
    if (this.controller) {
      this.controller.abort();
      this.controller = null;
    }
    this.isWatching = false;
    this.error = null;
    if (clearSnapshot) {
      this.runId = null;
      this.snapshot = null;
    }
    this.emit();
  }
}

export function createEvaluationWatcher(watchFn?: WatchFn): EvaluationWatchManager {
  return new EvaluationWatchManager(watchFn);
}

export const evaluationWatcher = new EvaluationWatchManager();
