"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Check,
  ExternalLink,
  FileCode2,
  FileText,
  FolderSync,
  Loader2,
  LogOut,
  RefreshCw,
  Search,
} from "@/components/icons";
import {
  completeGitHubOAuthCallback,
  disconnectGitHub,
  getGitHubOAuthUrl,
  getGitHubStatus,
  importGitHubFiles,
  listGitHubRepos,
  listGitHubRepoTree,
  syncGitHubRepo,
} from "@/lib/api";
import type {
  ChunkingStrategy,
  GitHubConnectorStatus,
  GitHubRepoItem,
  GitHubTreeFile,
} from "@/lib/types";

export function GitHubMark({ className = "w-6 h-6" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="currentColor"
      aria-hidden="true"
      className={className}
    >
      <path d="M12 .5C5.65.5.5 5.65.5 12a11.5 11.5 0 0 0 7.86 10.92c.58.1.79-.25.79-.56v-2c-3.2.7-3.87-1.37-3.87-1.37-.52-1.33-1.28-1.69-1.28-1.69-1.04-.71.08-.7.08-.7 1.15.08 1.76 1.18 1.76 1.18 1.03 1.76 2.69 1.25 3.35.96.1-.74.4-1.25.73-1.54-2.55-.29-5.23-1.28-5.23-5.68 0-1.25.45-2.28 1.18-3.08-.12-.29-.51-1.46.11-3.05 0 0 .97-.31 3.16 1.18a10.97 10.97 0 0 1 5.76 0c2.2-1.49 3.16-1.18 3.16-1.18.62 1.59.23 2.76.11 3.05.74.8 1.18 1.83 1.18 3.08 0 4.41-2.69 5.38-5.25 5.67.41.35.78 1.05.78 2.12v3.14c0 .31.21.67.8.56A11.5 11.5 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5Z" />
    </svg>
  );
}

interface GitHubConnectorCardProps {
  workspaceId: string;
  chunkStrategy?: ChunkingStrategy;
  onDocumentsChanged?: () => void | Promise<void>;
  ingestionActivity?: React.ReactNode;
}

export function GitHubConnectorCard({
  workspaceId,
  chunkStrategy = "recursive",
  onDocumentsChanged,
  ingestionActivity,
}: GitHubConnectorCardProps) {
  const [status, setStatus] = useState<GitHubConnectorStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [repos, setRepos] = useState<GitHubRepoItem[]>([]);
  const [selectedRepo, setSelectedRepo] = useState<string>("");
  const [branch, setBranch] = useState<string>("");
  const [commitSha, setCommitSha] = useState<string>("");
  const [files, setFiles] = useState<GitHubTreeFile[]>([]);
  const [treeLoading, setTreeLoading] = useState(false);
  const [search, setSearch] = useState("");
  const [category, setCategory] = useState<string>("");
  const [selectedPaths, setSelectedPaths] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  const loadStatusAndRepos = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const s = await getGitHubStatus();
      setStatus(s);
      if (s.connected) {
        const list = await listGitHubRepos();
        setRepos(list.repos);
        const initialRepo =
          (s.selected_repo && list.repos.some((r) => r.full_name === s.selected_repo)
            ? s.selected_repo
            : list.repos[0]?.full_name) || "";
        if (initialRepo) {
          setSelectedRepo((prev) => prev || initialRepo);
        }
      } else {
        setRepos([]);
        setFiles([]);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load GitHub connector.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (typeof window !== "undefined") {
      const params = new URLSearchParams(window.location.search);
      const gh = params.get("github");
      if (gh === "connected") {
        setMessage("GitHub connected successfully.");
        params.delete("github");
        const nextUrl = `${window.location.pathname}${params.toString() ? `?${params.toString()}` : ""}${window.location.hash}`;
        window.history.replaceState({}, "", nextUrl);
      } else if (gh === "error") {
        const reason = params.get("reason") || "oauth_failed";
        setError(`GitHub connection failed (${reason}).`);
        params.delete("github");
        params.delete("reason");
        const nextUrl = `${window.location.pathname}${params.toString() ? `?${params.toString()}` : ""}${window.location.hash}`;
        window.history.replaceState({}, "", nextUrl);
      }
    }
    void loadStatusAndRepos();
  }, [loadStatusAndRepos]);

  const loadTree = useCallback(
    async (repoName: string) => {
      if (!repoName) return;
      setTreeLoading(true);
      setError(null);
      try {
        const tree = await listGitHubRepoTree({
          repo: repoName,
          workspaceId,
        });
        setBranch(tree.branch);
        setCommitSha(tree.commit_sha || "");
        setFiles(tree.files);
        setSelectedPaths([]);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load repository files.");
      } finally {
        setTreeLoading(false);
      }
    },
    [workspaceId]
  );

  useEffect(() => {
    if (status?.connected && selectedRepo) {
      void loadTree(selectedRepo);
    }
  }, [status?.connected, selectedRepo, loadTree]);

  const filteredFiles = useMemo(() => {
    const q = search.trim().toLowerCase();
    return files.filter((f) => {
      if (category && f.category !== category) return false;
      if (q && !f.path.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [files, search, category]);

  const handleConnect = async () => {
    setError(null);
    setMessage(null);
    setBusy(true);
    try {
      const oauth = await getGitHubOAuthUrl();
      if (oauth.mode === "mock") {
        await completeGitHubOAuthCallback({
          code: "mock-oauth-code",
          state: oauth.state,
        });
        await loadStatusAndRepos();
        setMessage("Connected to GitHub (mock mode).");
        setBusy(false);
        return;
      }
      window.location.href = oauth.auth_url;
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to connect GitHub.");
      setBusy(false);
    }
  };

  const handleDisconnect = async () => {
    setBusy(true);
    setError(null);
    setMessage(null);
    try {
      const next = await disconnectGitHub();
      setStatus(next);
      setRepos([]);
      setFiles([]);
      setSelectedRepo("");
      setSelectedPaths([]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to disconnect GitHub.");
    } finally {
      setBusy(false);
    }
  };

  const handleImportSelected = async () => {
    if (!selectedRepo || selectedPaths.length === 0) return;
    setBusy(true);
    setError(null);
    setMessage(null);
    try {
      const res = await importGitHubFiles({
        repo: selectedRepo,
        branch: branch || undefined,
        paths: selectedPaths,
        workspaceId,
        strategy: chunkStrategy,
      });
      setMessage(
        `Indexed ${res.indexed_count}, skipped ${res.skipped_count} unchanged` +
          (res.failed_count > 0 ? `, ${res.failed_count} failed` : "") +
          ` (${res.total_chunks_created} chunks).`
      );
      setSelectedPaths([]);
      await loadTree(selectedRepo);
      await onDocumentsChanged?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to import selected files.");
    } finally {
      setBusy(false);
    }
  };

  const handleSyncRepo = async () => {
    if (!selectedRepo) return;
    setBusy(true);
    setError(null);
    setMessage(null);
    try {
      const res = await syncGitHubRepo({
        repo: selectedRepo,
        branch: branch || undefined,
        workspaceId,
        strategy: chunkStrategy,
      });
      setMessage(
        `Sync complete: ${res.indexed_count} indexed, ${res.skipped_count} unchanged` +
          (res.failed_count > 0 ? `, ${res.failed_count} failed` : "") +
          `.`
      );
      await loadTree(selectedRepo);
      await onDocumentsChanged?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Repository sync failed.");
    } finally {
      setBusy(false);
    }
  };

  const togglePath = (path: string) => {
    setSelectedPaths((prev) =>
      prev.includes(path) ? prev.filter((p) => p !== path) : [...prev, path]
    );
  };

  const isConnected = Boolean(status?.connected);

  return (
    <div className="rounded-2xl bg-paper border border-[var(--border-subtle)] overflow-hidden">
      {/* Header */}
      <div className="px-3.5 sm:px-5 py-3 sm:py-4 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 sm:gap-3 border-b border-[var(--border-subtle)]">
        <div className="flex items-center gap-3 min-w-0">
          <div className="w-7 h-7 rounded-lg flex items-center justify-center text-ink shrink-0">
            <GitHubMark className="w-6 h-6" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="text-[14px] font-semibold text-ink">GitHub</span>
              <span className="text-[11px] sm:text-[11.5px] text-muted">
                &middot;{" "}
                {loading
                  ? "Checking…"
                  : isConnected
                  ? status?.mode === "mock"
                    ? "Connected (mock)"
                    : "Connected"
                  : status?.needs_reauth
                  ? "Needs reconnect"
                  : "Not connected"}
              </span>
            </div>
            <div className="text-[11.5px] sm:text-[12px] text-muted truncate">
              {isConnected
                ? status?.login
                  ? `@${status.login}`
                  : "Connected GitHub account"
                : "Index READMEs, docs, and source files with incremental commit-SHA sync"}
            </div>
          </div>
        </div>

        {isConnected ? (
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              disabled={busy || !selectedRepo}
              onClick={() => void handleSyncRepo()}
              className="ragvion-accent-btn h-8 px-3 rounded-lg text-[12.5px] font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              {busy ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <FolderSync className="w-3.5 h-3.5" />
              )}
              Sync Repo
            </button>
            <button
              type="button"
              disabled={busy || !selectedRepo}
              onClick={() => void loadTree(selectedRepo)}
              aria-label="Refresh GitHub repository files"
              title="Refresh"
              className="h-8 w-8 rounded-lg border border-[var(--border-subtle)] hover:bg-[var(--surface-hover)] flex items-center justify-center text-muted hover:text-ink transition cursor-pointer disabled:opacity-50"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${treeLoading ? "animate-spin" : ""}`} />
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleDisconnect()}
              className="h-8 px-2.5 rounded-lg border border-[var(--border-subtle)] hover:bg-[var(--surface-hover)] text-[12px] text-secondary hover:text-red-500 inline-flex items-center gap-1 transition-colors cursor-pointer disabled:opacity-50"
            >
              <LogOut className="w-3.5 h-3.5" />
              Disconnect
            </button>
          </div>
        ) : (
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              disabled={busy || loading}
              onClick={() => void handleConnect()}
              className="ragvion-accent-btn h-9 px-3.5 rounded-lg text-[13px] font-medium inline-flex items-center gap-2 cursor-pointer disabled:opacity-50"
            >
              {busy ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <GitHubMark className="w-4 h-4" />
              )}
              {status?.needs_reauth ? "Reconnect GitHub" : "Connect GitHub"}
            </button>
          </div>
        )}
      </div>

      {/* Scoped GitHub Ingestion Activity */}
      {ingestionActivity}

      {/* Body */}
      {!isConnected ? (
        <div className="px-4 sm:px-5 py-5 text-[13px] text-secondary space-y-2">
          <p className="m-0 leading-relaxed">
            Connect the RAGVION GitHub App to browse accessible repositories, select documentation or code files, and keep your workspace updated incrementally via commit SHAs.
          </p>
          {status?.install_url && (
            <a
              href={status.install_url}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 text-[12px] font-medium text-ink hover:opacity-80 underline underline-offset-2"
            >
              Manage repository access on GitHub
              <ExternalLink className="w-3 h-3" />
            </a>
          )}
          {error && <div className="text-[12px] text-rose-500">{error}</div>}
        </div>
      ) : (
        <div className="divide-y divide-[var(--border-subtle)]">
          {/* Repo + Filter Controls */}
          <div className="px-3.5 sm:px-5 py-3 flex flex-col sm:flex-row sm:items-center gap-2.5 bg-alabaster/40">
            <select
              value={selectedRepo}
              onChange={(e) => setSelectedRepo(e.target.value)}
              aria-label="Select GitHub repository"
              className="h-8 rounded-lg border border-[var(--border-subtle)] bg-paper px-2.5 text-[12.5px] text-ink outline-none min-w-[200px]"
            >
              {repos.length === 0 ? (
                <option value="">No repositories available</option>
              ) : (
                repos.map((r) => (
                  <option key={r.full_name} value={r.full_name}>
                    {r.full_name} {r.private ? "(Private)" : ""}
                  </option>
                ))
              )}
            </select>

            <div className="relative flex-1 min-w-0">
              <Search className="w-3.5 h-3.5 text-muted absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filter paths (e.g. docs/, README, .py)…"
                className="w-full h-8 rounded-lg border border-[var(--border-subtle)] bg-paper pl-8 pr-3 text-[12.5px] text-ink outline-none placeholder:text-muted/70"
              />
            </div>

            <select
              value={category}
              onChange={(e) => setCategory(e.target.value)}
              aria-label="Filter file category"
              className="h-8 rounded-lg border border-[var(--border-subtle)] bg-paper px-2.5 text-[12px] text-ink outline-none"
            >
              <option value="">All files</option>
              <option value="readme">README</option>
              <option value="docs">Docs</option>
              <option value="code">Code</option>
              <option value="config">Config</option>
            </select>

            {branch && (
              <span className="text-[11px] text-muted whitespace-nowrap tabular-nums">
                {branch}
                {commitSha ? ` @ ${commitSha.slice(0, 7)}` : ""}
              </span>
            )}
          </div>

          {/* Feedback banner */}
          {(error || message) && (
            <div
              className={`px-4 py-2 text-[12px] ${
                error
                  ? "text-rose-600 dark:text-rose-400 bg-rose-500/[0.06]"
                  : "text-emerald-700 dark:text-emerald-400 bg-emerald-500/[0.06]"
              }`}
            >
              {error || message}
            </div>
          )}

          {/* File Tree */}
          <div className="max-h-72 overflow-y-auto divide-y divide-[var(--border-subtle)]/60">
            {treeLoading ? (
              <div className="px-4 py-8 text-center text-[12.5px] text-muted inline-flex w-full items-center justify-center gap-2">
                <Loader2 className="w-4 h-4 animate-spin" />
                Loading repository files…
              </div>
            ) : filteredFiles.length === 0 ? (
              <div className="px-4 py-6 text-center text-[12.5px] text-muted">
                No matching supported files found in this repository.
              </div>
            ) : (
              filteredFiles.map((f) => {
                const checked = selectedPaths.includes(f.path);
                const isCode = f.category === "code" || f.category === "config";
                return (
                  <label
                    key={f.path}
                    className="flex items-center gap-3 px-4 py-2.5 hover:bg-[var(--surface-hover)]/60 transition-colors cursor-pointer text-[12.5px]"
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => togglePath(f.path)}
                      className="rounded border-[var(--border-subtle)] accent-[var(--accent-primary)] shrink-0"
                    />
                    {isCode ? (
                      <FileCode2 className="w-4 h-4 text-muted shrink-0" />
                    ) : (
                      <FileText className="w-4 h-4 text-muted shrink-0" />
                    )}
                    <span className="flex-1 min-w-0 truncate text-ink font-mono text-[12px]">
                      {f.path}
                    </span>
                    <span className="text-[11px] text-muted uppercase tracking-wide shrink-0">
                      {f.category}
                    </span>
                    {(f.ingested_status === "completed" || f.ingested_status === "indexed") && !f.outdated && (
                      <span className="inline-flex items-center gap-1 text-[11px] font-medium text-emerald-700 dark:text-emerald-400 shrink-0">
                        <Check className="w-3 h-3" />
                        Indexed
                      </span>
                    )}
                    {f.outdated && (
                      <span className="text-[11px] font-medium text-amber-600 dark:text-amber-400 shrink-0">
                        Updated
                      </span>
                    )}
                  </label>
                );
              })
            )}
          </div>

          {/* Selection Action Bar */}
          {selectedPaths.length > 0 && (
            <div className="px-4 py-2.5 bg-alabaster/50 flex items-center justify-between gap-2 text-[12px]">
              <span className="text-muted">
                {selectedPaths.length} file{selectedPaths.length === 1 ? "" : "s"} selected
              </span>
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleImportSelected()}
                className="ragvion-accent-btn h-8 px-3 rounded-lg text-[12px] font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
              >
                {busy && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                Import Selected
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
