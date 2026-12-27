"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Check,
  ExternalLink,
  FileText,
  FolderSync,
  Loader2,
  LogOut,
  RefreshCw,
  Search,
} from "@/components/icons";
import {
  disconnectNotion,
  getNotionOAuthUrl,
  getNotionStatus,
  importNotionPages,
  listNotionPages,
  syncNotionWorkspace,
} from "@/lib/api";
import type {
  ChunkingStrategy,
  NotionConnectorStatus,
  NotionPageItem,
} from "@/lib/types";

export function NotionMark({ className = "w-6 h-6" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
    >
      <path d="M5.5 4.8L16.2 3.8c.9-.08 1.5.12 2.1.62l2.1 1.68c.26.21.35.42.35.72v12.1c0 .72-.28 1.24-1.08 1.32L8.2 21.1c-.82.06-1.42-.14-1.92-.68l-2.18-2.36c-.36-.38-.52-.78-.52-1.36V6.2c0-.76.34-1.3 1.92-1.4Z" />
      <path d="M9 17.5v-8l6.2 7.5V9" />
      <path d="M7.6 9.5h2.2" />
      <path d="M13.8 9h2.6" />
    </svg>
  );
}

interface NotionConnectorCardProps {
  workspaceId: string;
  chunkStrategy?: ChunkingStrategy;
  onDocumentsChanged?: () => void | Promise<void>;
  ingestionActivity?: React.ReactNode;
}

export function NotionConnectorCard({
  workspaceId,
  chunkStrategy = "recursive",
  onDocumentsChanged,
  ingestionActivity,
}: NotionConnectorCardProps) {
  const [status, setStatus] = useState<NotionConnectorStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [pages, setPages] = useState<NotionPageItem[]>([]);
  const [pagesLoading, setPagesLoading] = useState(false);
  const [search, setSearch] = useState("");
  const [objectType, setObjectType] = useState<string>("");
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  const loadPages = useCallback(
    async (opts?: { q?: string; type?: string }) => {
      setPagesLoading(true);
      setError(null);
      try {
        const res = await listNotionPages({
          search: opts?.q ?? search,
          objectType: opts?.type ?? objectType,
          workspaceId,
        });
        setPages(res.pages);
        setSelectedIds((prev) => prev.filter((id) => res.pages.some((p) => p.id === id)));
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load Notion pages.");
      } finally {
        setPagesLoading(false);
      }
    },
    [search, objectType, workspaceId]
  );

  const loadStatusAndPages = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const s = await getNotionStatus();
      setStatus(s);
      if (s.connected) {
        const res = await listNotionPages({ workspaceId });
        setPages(res.pages);
      } else {
        setPages([]);
        setSelectedIds([]);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load Notion connector.");
    } finally {
      setLoading(false);
    }
  }, [workspaceId]);

  useEffect(() => {
    if (typeof window !== "undefined") {
      const params = new URLSearchParams(window.location.search);
      const notionParam = params.get("notion");
      if (notionParam === "connected") {
        setMessage("Notion workspace connected successfully.");
        params.delete("notion");
        const nextUrl = `${window.location.pathname}${params.toString() ? `?${params.toString()}` : ""}${window.location.hash}`;
        window.history.replaceState({}, "", nextUrl);
      } else if (notionParam === "error") {
        const reason = params.get("reason") || "oauth_failed";
        setError(`Notion connection failed (${reason}).`);
        params.delete("notion");
        params.delete("reason");
        const nextUrl = `${window.location.pathname}${params.toString() ? `?${params.toString()}` : ""}${window.location.hash}`;
        window.history.replaceState({}, "", nextUrl);
      }
    }
    void loadStatusAndPages();
  }, [loadStatusAndPages]);

  const handleConnect = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await getNotionOAuthUrl();
      if (res.mode === "mock") {
        await loadStatusAndPages();
        setMessage("Connected in local Notion demo mode.");
        return;
      }
      window.location.href = res.auth_url;
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to initiate Notion OAuth.");
    } finally {
      setBusy(false);
    }
  };

  const handleDisconnect = async () => {
    setBusy(true);
    setError(null);
    setMessage(null);
    try {
      const next = await disconnectNotion();
      setStatus(next);
      setPages([]);
      setSelectedIds([]);
      setMessage("Notion disconnected. Previously imported documents remain in your vault.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to disconnect Notion.");
    } finally {
      setBusy(false);
    }
  };

  const handleImportSelected = async () => {
    if (selectedIds.length === 0) return;
    setBusy(true);
    setError(null);
    setMessage(null);
    try {
      const res = await importNotionPages({
        pageIds: selectedIds,
        workspaceId,
        strategy: chunkStrategy,
      });
      setMessage(
        `Imported ${res.indexed_count} item(s) (${res.total_chunks_created} chunks)` +
          (res.skipped_count > 0 ? `, ${res.skipped_count} unchanged` : "") +
          (res.failed_count > 0 ? `, ${res.failed_count} failed` : "") +
          "."
      );
      setSelectedIds([]);
      await Promise.all([loadStatusAndPages(), onDocumentsChanged?.()]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Notion import failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleSyncAll = async (fullResync = false) => {
    setBusy(true);
    setError(null);
    setMessage(null);
    try {
      const res = await syncNotionWorkspace({
        workspaceId,
        fullResync,
        strategy: chunkStrategy,
      });
      setMessage(
        `Sync complete: ${res.indexed_count} updated, ${res.skipped_count} unchanged` +
          (res.failed_count > 0 ? `, ${res.failed_count} failed` : "") +
          "."
      );
      await Promise.all([loadStatusAndPages(), onDocumentsChanged?.()]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Notion sync failed.");
    } finally {
      setBusy(false);
    }
  };

  const filteredPages = useMemo(() => {
    const q = search.trim().toLowerCase();
    return pages.filter((p) => {
      if (objectType && p.object_type !== objectType) return false;
      if (q && !p.title.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [pages, search, objectType]);

  const toggleId = (id: string) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const toggleSelectAll = () => {
    if (selectedIds.length === filteredPages.length && filteredPages.length > 0) {
      setSelectedIds([]);
    } else {
      setSelectedIds(filteredPages.map((p) => p.id));
    }
  };

  return (
    <section className="paper-card rounded-2xl p-4 sm:p-5 md:p-6 space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="flex items-start gap-3 min-w-0">
          <span className="w-10 h-10 rounded-xl bg-[var(--surface-stone)]/80 border border-[var(--border-subtle)] flex items-center justify-center shrink-0">
            <NotionMark className="w-5 h-5 text-ink" />
          </span>
          <div className="min-w-0">
            <div className="flex items-center flex-wrap gap-2">
              <h2 className="text-base font-semibold text-ink m-0">Notion</h2>
              {status?.connected && (
                <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium bg-emerald-500/12 text-emerald-700 dark:text-emerald-400 border border-emerald-500/25">
                  <Check className="w-3 h-3" />
                  Connected
                </span>
              )}
              {status?.mode === "mock" && (
                <span className="px-2 py-0.5 rounded-full text-[10.5px] font-mono bg-amber-500/10 text-amber-600 dark:text-amber-400 border border-amber-500/25">
                  Demo Mode
                </span>
              )}
            </div>
            <p className="text-xs text-secondary mt-0.5 mb-0">
              {status?.connected
                ? `Workspace: ${status.workspace_name || "Notion"}${
                    status.last_sync_at
                      ? ` · Last synced ${new Date(status.last_sync_at).toLocaleString()}`
                      : ""
                  }`
                : "Connect your Notion workspace via Public OAuth to index pages and databases with incremental sync."}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0 flex-wrap">
          {status?.connected ? (
            <>
              <button
                type="button"
                onClick={handleConnect}
                disabled={busy}
                className="ragvion-btn h-8 px-3 rounded-lg border border-[var(--border-subtle)] text-xs font-medium text-ink hover:bg-[var(--surface-hover)] inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                <span>Manage pages</span>
              </button>
              <button
                type="button"
                onClick={() => void handleSyncAll(false)}
                disabled={busy}
                className="ragvion-btn h-8 px-3 rounded-lg border border-[var(--border-subtle)] text-xs font-medium text-ink hover:bg-[var(--surface-hover)] inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
              >
                <FolderSync className="w-3.5 h-3.5" />
                <span>Sync</span>
              </button>
              <button
                type="button"
                onClick={handleDisconnect}
                disabled={busy}
                className="ragvion-btn h-8 px-3 rounded-lg border border-[var(--border-subtle)] text-xs font-medium text-muted hover:text-red-500 hover:border-red-500/30 inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
              >
                <LogOut className="w-3.5 h-3.5" />
                <span>Disconnect</span>
              </button>
            </>
          ) : (
            <button
              type="button"
              onClick={handleConnect}
              disabled={busy || loading}
              className="ragvion-accent-btn h-9 px-4 rounded-xl text-xs font-semibold inline-flex items-center gap-2 cursor-pointer disabled:opacity-50"
            >
              {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <NotionMark className="w-4 h-4" />}
              <span>Connect Notion</span>
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="p-2.5 rounded-xl bg-red-500/10 border border-red-500/25 text-xs text-red-500 dark:text-red-400">
          {error}
        </div>
      )}
      {message && (
        <div className="p-2.5 rounded-xl bg-emerald-500/10 border border-emerald-500/25 text-xs text-emerald-700 dark:text-emerald-400">
          {message}
        </div>
      )}

      {loading ? (
        <div className="flex items-center gap-2 text-xs text-muted py-4">
          <Loader2 className="w-3.5 h-3.5 animate-spin" />
          <span>Checking Notion connection…</span>
        </div>
      ) : status?.connected ? (
        <div className="space-y-3">
          {status.mode === "mock" && (
            <p className="text-[11.5px] text-muted m-0">
              Showing deterministic demo pages and a database. Set{" "}
              <code className="font-mono text-[11px] px-1 py-0.5 rounded bg-[var(--surface-hover)]">
                NOTION_CLIENT_ID
              </code>
              ,{" "}
              <code className="font-mono text-[11px] px-1 py-0.5 rounded bg-[var(--surface-hover)]">
                NOTION_CLIENT_SECRET
              </code>
              , and{" "}
              <code className="font-mono text-[11px] px-1 py-0.5 rounded bg-[var(--surface-hover)]">
                NOTION_MOCK_MODE=false
              </code>{" "}
              in <code className="font-mono text-[11px]">backend/.env</code> to connect your live Notion account.
            </p>
          )}

          <div className="flex flex-col sm:flex-row gap-2">
            <div className="relative flex-1 min-w-0">
              <Search className="w-3.5 h-3.5 text-muted absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void loadPages({ q: search });
                }}
                placeholder="Search shared pages or databases..."
                className="w-full h-9 pl-8 pr-3 rounded-xl bg-alabaster border border-[var(--border-subtle)] text-xs text-ink outline-none focus:border-ink/30"
              />
            </div>

            <select
              value={objectType}
              onChange={(e) => {
                setObjectType(e.target.value);
                void loadPages({ type: e.target.value });
              }}
              aria-label="Filter Notion item type"
              className="h-9 px-3 rounded-xl bg-alabaster border border-[var(--border-subtle)] text-xs text-ink outline-none cursor-pointer"
            >
              <option value="">All types</option>
              <option value="page">Pages</option>
              <option value="database">Databases</option>
            </select>

            <button
              type="button"
              onClick={() => void loadPages()}
              disabled={pagesLoading}
              className="ragvion-btn h-9 px-3 rounded-xl border border-[var(--border-subtle)] text-xs font-medium text-ink hover:bg-[var(--surface-hover)] inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${pagesLoading ? "animate-spin" : ""}`} />
              <span>Refresh</span>
            </button>
          </div>

          <div className="rounded-xl border border-[var(--border-subtle)] bg-alabaster/40 overflow-hidden">
            <div className="px-3 py-2 border-b border-[var(--border-subtle)] flex items-center justify-between gap-2 text-[11px] text-muted">
              <button
                type="button"
                onClick={toggleSelectAll}
                className="font-medium text-secondary hover:text-ink cursor-pointer"
              >
                {selectedIds.length === filteredPages.length && filteredPages.length > 0
                  ? "Clear selection"
                  : `Select all (${filteredPages.length})`}
              </button>
              <span className="font-mono">{selectedIds.length} selected</span>
            </div>

            {pagesLoading ? (
              <div className="p-4 flex items-center justify-center gap-2 text-xs text-muted">
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                <span>Loading Notion pages…</span>
              </div>
            ) : filteredPages.length === 0 ? (
              <div className="p-5 text-center text-xs text-muted space-y-1">
                <p className="m-0">No shared Notion pages or databases match your filter.</p>
                <p className="m-0">
                  Click <strong className="text-ink">Manage pages</strong> to grant RAGvion access to additional pages.
                </p>
              </div>
            ) : (
              <ul className="divide-y divide-[var(--border-subtle)] max-h-[280px] overflow-y-auto m-0 p-0 list-none ragvion-scrollbar">
                {filteredPages.map((item) => {
                  const checked = selectedIds.includes(item.id);
                  return (
                    <li
                      key={item.id}
                      className="px-3 py-2.5 flex items-center justify-between gap-2.5 hover:bg-[var(--surface-hover)]/60 transition-colors"
                    >
                      <label className="flex items-center gap-2.5 min-w-0 flex-1 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleId(item.id)}
                          className="rounded shrink-0"
                        />
                        <span className="w-5 h-5 flex items-center justify-center shrink-0 text-sm">
                          {item.icon && !item.icon.startsWith("http") ? (
                            item.icon
                          ) : (
                            <FileText className="w-3.5 h-3.5 text-muted" />
                          )}
                        </span>
                        <span className="min-w-0 flex-1">
                          <span className="flex items-center gap-1.5 min-w-0">
                            <span className="text-xs font-medium text-ink truncate">
                              {item.title}
                            </span>
                            <span className="text-[10px] font-mono uppercase px-1.5 py-0.5 rounded bg-[var(--surface-stone)] text-muted shrink-0">
                              {item.object_type === "database" ? "DB" : "Page"}
                            </span>
                            {item.ingested_status === "completed" && !item.outdated && (
                              <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/12 text-emerald-700 dark:text-emerald-400 shrink-0">
                                Indexed
                              </span>
                            )}
                            {item.outdated && (
                              <span className="text-[10px] px-1.5 py-0.5 rounded bg-amber-500/12 text-amber-600 dark:text-amber-400 shrink-0">
                                Updated
                              </span>
                            )}
                          </span>
                          {item.last_edited_time && (
                            <span className="block text-[10.5px] text-muted font-mono mt-0.5">
                              Edited {new Date(item.last_edited_time).toLocaleString()}
                            </span>
                          )}
                        </span>
                      </label>

                      {item.url && (
                        <a
                          href={item.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          aria-label={`Open ${item.title} in Notion`}
                          className="p-1.5 rounded-lg text-muted hover:text-ink hover:bg-[var(--surface-hover)] shrink-0"
                        >
                          <ExternalLink className="w-3.5 h-3.5" />
                        </a>
                      )}
                    </li>
                  );
                })}
              </ul>
            )}
          </div>

          <div className="flex items-center justify-between gap-2 flex-wrap">
            <span className="text-[11px] text-muted">
              Only pages explicitly shared during OAuth consent are visible here.
            </span>
            <button
              type="button"
              onClick={() => void handleImportSelected()}
              disabled={busy || selectedIds.length === 0}
              className="ragvion-accent-btn h-8 px-3.5 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed"
            >
              {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : null}
              <span>
                Import selected{selectedIds.length > 0 ? ` (${selectedIds.length})` : ""}
              </span>
            </button>
          </div>
        </div>
      ) : null}

      {ingestionActivity}
    </section>
  );
}
