"use client";

import type { DynamicGreeting } from "@/lib/greetings";
import React, { useCallback, useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { Loader2, AlertCircle, Upload, Trash2, FileText, Menu, Plus, ArrowLeft } from "@/components/icons";
import { createSmoothTextStreamer, SmoothTextStreamer } from "@/lib/smoothStream";
import {
  ActiveTab,
  BenchmarkRunResponse,
  ChatSession,
  ChatThreadItem,
  ChunkingStrategy,
  DriveTestReport,
  EvaluationDataset,
  EvaluationRunSummary,
  EvaluationHistoryStats,
  EvaluationSample,
  GoogleDriveBreadcrumb,
  GoogleDriveConnectorStatus,
  GoogleDriveFile,
  ManagedDocument,
  ObservabilityStats,
  QueryMode,
  RagvionPreferences,
  RetrievalStrategy,
  ThemeMode,
  TraceRecord,
  UserAccountState,
  WorkspaceItem,
} from "@/lib/types";
import {
  authChangePassword,
  authLogout,
  batchImportGoogleDriveFiles,
  checkBackendHealth,
  createConversation,
  createEvalDataset,
  createWorkspace,
  deleteConversation,
  deleteDocument,
  deleteEvalDataset,
  duplicateEvalDataset,
  deleteUserAccount,
  deleteWorkspace,
  disconnectDriveConnector,
  fetchAccountProfile,
  fetchEvaluationHistoryStats,
  cancelEvaluationRun,
  resumeEvaluationRun,
  fetchGuestEvalDataset,
  fetchObservabilityStats,
  fetchRecentTraces,
  getConversationMessages,
  editConversationMessage,
  getDocumentStatus,
  getDriveOAuthUrl,
  getDrivePickerConfig,
  getDriveStatus,
  guestClearSession,
  guestDeleteDocument,
  guestStreamChatCompletion,
  guestUploadDocument,
  importGoogleDriveFile,
  listConversations,
  listDocuments,
  rechunkDocument,
  listEvalDatasets,
  listEvalRuns,
  listGoogleDriveFiles,
  listWorkspaces,
  removeUserAvatar,
  renameConversation,
  retryDocument,
  runEvaluationBenchmark,
  runGuestEvaluationBenchmark,
  saveUserPreferences,
  sendChatCompletion,
  streamChatCompletion,
  updateConversationState,
  updateEvalDataset,
  watchEvaluationRun,
  submitResponseFeedback,
  submitGuestResponseFeedback,
  syncGoogleDrive,
  testDriveConnection,
  updateDriveFolder,
  uploadDocument,
  uploadUserAvatar,
} from "@/lib/api";
import { openGoogleDrivePicker } from "@/lib/googlePicker";
import { Sidebar } from "@/components/layout/Sidebar";
import { SearchConversationsModal } from "@/components/layout/SearchConversationsModal";
import { UnifiedAskView } from "@/components/UnifiedAskView";
import { VaultView } from "@/components/VaultView";
import { TelemetryView } from "@/components/TelemetryView";
import { SettingsView } from "@/components/SettingsView";
import { GuestSignInGate } from "@/components/GuestSignInGate";
import { RagvionLogo } from "@/components/shared/RagvionLogo";

interface RagvionHomePageProps {
  initialGreeting: DynamicGreeting;
  initialGreetingSessionKey: string;
}

export default function RagvionHomePage({ initialGreeting, initialGreetingSessionKey }: RagvionHomePageProps) {
  const router = useRouter();
  const [bootstrapping, setBootstrapping] = useState(true);
  const [account, setAccount] = useState<UserAccountState | null>(null);
  const [theme, setTheme] = useState<ThemeMode>("dark");
  const [activeTab, setActiveTab] = useState<ActiveTab>("ask");
  const previousTabRef = useRef<ActiveTab>("ask");
  const tabHistoryRef = useRef<ActiveTab[]>([]);
  const returningToPreviousTabRef = useRef(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileDrawerOpen, setMobileDrawerOpen] = useState(false);
  const [searchModalOpen, setSearchModalOpen] = useState(false);
  const [backendOnline, setBackendOnline] = useState(true);
  const [globalError, setGlobalError] = useState<string | null>(null);

  // Ephemeral Guest Session ID strictly in React memory (never persisted)
  const guestSessionRef = useRef<string>("");
  const getGuestSessionId = () => {
    if (!guestSessionRef.current) {
      const rand =
        typeof crypto !== "undefined" && crypto.randomUUID
          ? crypto.randomUUID().replace(/-/g, "").slice(0, 16)
          : `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}`;
      guestSessionRef.current = `guest_${rand}`;
    }
    return guestSessionRef.current;
  };

  const isGuest = !account || account.signed_in === false;

  // Workspaces & Documents
  const [workspaces, setWorkspaces] = useState<WorkspaceItem[]>([]);
  const [activeWorkspaceId, setActiveWorkspaceId] = useState<string>("");
  const [documents, setDocuments] = useState<ManagedDocument[]>([]);
  const [driveStatus, setDriveStatus] = useState<GoogleDriveConnectorStatus | null>(null);
  const [driveFiles, setDriveFiles] = useState<GoogleDriveFile[]>([]);
  const [driveBreadcrumbs, setDriveBreadcrumbs] = useState<GoogleDriveBreadcrumb[]>([
    { id: "root", name: "My Drive" },
  ]);
  const [driveNextPageToken, setDriveNextPageToken] = useState<string | null>(null);
  const [driveFolderId, setDriveFolderId] = useState<string>("root");
  const [driveSearchQuery, setDriveSearchQuery] = useState<string>("");
  const [driveTestReport, setDriveTestReport] = useState<DriveTestReport | null>(null);
  const [driveLoading, setDriveLoading] = useState(false);
  const [importingId, setImportingId] = useState<string | null>(null);
  const [guestUploading, setGuestUploading] = useState(false);
  const guestFileInputRef = useRef<HTMLInputElement>(null);

  // Single Unified Chat / Ask State
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string>("");
  const [greetingSessionKey, setGreetingSessionKey] = useState(initialGreetingSessionKey);
  const [sessionSearch, setSessionSearch] = useState<string>("");
  const [isSearchingSessions, setIsSearchingSessions] = useState(false);
  const searchDebounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const searchSeqRef = useRef<number>(0);
  const [query, setQuery] = useState("");
  const [selectedContext, setSelectedContext] = useState("");
  const [strategy, setStrategy] = useState<RetrievalStrategy>("hybrid_rerank");
  const [queryMode, setQueryMode] = useState<QueryMode>("rewrite");
  const [topK, setTopK] = useState(4);
  const [isLoading, setIsLoading] = useState(false);
  const [streamingMessageId, setStreamingMessageId] = useState<string | null>(null);
  const streamingConvIdRef = useRef<string | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const submittingRef = useRef<boolean>(false);

  // Evaluation, Observability & A/B Telemetry
  const [stats, setStats] = useState<ObservabilityStats | null>(null);
  const [traces, setTraces] = useState<TraceRecord[]>([]);
  const [datasets, setDatasets] = useState<EvaluationDataset[]>([]);
  const [goldenSamples, setGoldenSamples] = useState<EvaluationSample[]>([]);
  const [guestTraces, setGuestTraces] = useState<TraceRecord[]>([]);
  const [runs, setRuns] = useState<EvaluationRunSummary[]>([]);
  const [evaluationHistoryStats, setEvaluationHistoryStats] = useState<EvaluationHistoryStats | null>(null);
  const [benchmarkReport, setBenchmarkReport] = useState<BenchmarkRunResponse | null>(null);
  const [benchmarkProgress, setBenchmarkProgress] = useState<BenchmarkRunResponse | null>(null);
  const [activeEvaluationRunId, setActiveEvaluationRunId] = useState<string | null>(null);
  const [benchmarkLoading, setBenchmarkLoading] = useState(false);
  const autoBenchStartedRef = useRef<boolean>(false);

  const selectedFiles = documents.filter((d) => d.selected && d.status === "completed");
  const activeSession: ChatSession = sessions.find((s) => s.id === activeSessionId) || {
    id: activeSessionId || "draft",
    title: "New Conversation",
    messages: [],
    updatedAt: "",
  };

  useEffect(() => {
    if (activeTab === "ask" && activeSession.messages.length === 0) {
      document.title = "Ragvion";
      return;
    }

    const sectionTitle =
      activeTab === "ask"
        ? activeSession.title
        : {
            documents: "Documents",
            eval: "Eval & Traces",
            settings: "Settings",
            ask: "Ask Ragvion",
          }[activeTab];

    document.title = `${sectionTitle} | Ragvion`;
  }, [activeTab, activeSession.messages.length, activeSession.title]);

  const applyTheme = useCallback((mode: ThemeMode) => {
    setTheme(mode);
    const root = document.documentElement;
    if (mode === "dark") {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
    try {
      window.localStorage.setItem("ragvion_theme", mode);
    } catch {}
  }, []);

  const loadWorkspaceData = useCallback(async (wsId: string) => {
    const [docs, convs, archived] = await Promise.all([
      listDocuments(wsId), listConversations(wsId), listConversations(wsId, undefined, true),
    ]);
    setDocuments(docs);
    const mappedSessions: ChatSession[] = [...convs, ...archived].map((c: any) => ({
      id: c.id,
      workspaceId: c.workspace_id,
      title: c.title,
      messages: [],
      updatedAt: c.updated_at,
      messageCount: c.message_count,
      isPinned: Boolean(c.is_pinned),
      isUnread: Boolean(c.is_unread),
      isArchived: Boolean(c.is_archived),
      pinnedAt: c.pinned_at || null,
    }));
    setSessions(mappedSessions);
    // Start on Ask Hero Landing unless user selects an existing conversation from History sidebar
    setActiveSessionId("");
  }, []);

  useEffect(() => {
    let mounted = true;
    const savedTheme = (typeof window !== "undefined" ? window.localStorage.getItem("ragvion_theme") : null) as ThemeMode | null;
    if (savedTheme === "light" || savedTheme === "dark") {
      applyTheme(savedTheme);
    } else {
      applyTheme("dark");
    }

    // Hydrate persisted sidebar collapsed preference safely client-side (default collapsed on tablet)
    try {
      const savedCollapse = window.localStorage.getItem("ragvion_sidebar_collapsed");
      if (savedCollapse === "true") {
        setSidebarCollapsed(true);
      } else if (savedCollapse === "false") {
        setSidebarCollapsed(false);
      } else if (window.innerWidth >= 768 && window.innerWidth < 1200) {
        setSidebarCollapsed(true);
      }
    } catch {}
    // Enable smooth theme transitions only after initial theme synchronization prevents flash
    requestAnimationFrame(() => {
      document.documentElement.classList.add("theme-ready");
    });

    const urlParams = new URLSearchParams(window.location.search);
    const requestedTab = urlParams.get("tab");
    if (requestedTab === "workspace") {
      setActiveTab("ask");
      window.history.replaceState(null, "", "/");
    } else if (requestedTab === "vault") {
      setActiveTab("documents");
    } else if (requestedTab && ["ask", "documents", "eval", "settings"].includes(requestedTab)) {
      setActiveTab(requestedTab as ActiveTab);
    }

    async function bootstrap() {
      const healthPromise = checkBackendHealth().then((healthy) => {
        if (mounted) setBackendOnline(healthy);
        return healthy;
      });
      try {
        const [profile] = await Promise.all([fetchAccountProfile(), healthPromise]);
        if (!mounted) return;
        setAccount(profile);
        if (!savedTheme && profile?.preferences?.theme) {
          applyTheme(profile.preferences.theme);
        }
        setStrategy(profile.preferences.default_retrieval_strategy);
        setQueryMode(profile.preferences.default_query_mode);
        setTopK(profile.preferences.default_top_k);
        setDriveFolderId(profile.google_drive.folder_id || "root");

        const [wsList, dStatus] = await Promise.all([
          listWorkspaces(),
          getDriveStatus().catch(() => null),
        ]);
        if (!mounted) return;
        setWorkspaces(wsList);
        if (dStatus) {
          setDriveStatus(dStatus);
          setDriveFolderId(dStatus.default_folder_id || "root");
        }
        const firstWs = wsList[0]?.id || "";
        setActiveWorkspaceId(firstWs);
        if (firstWs) {
          await loadWorkspaceData(firstWs);
        }
        setBootstrapping(false);
      } catch {
        if (mounted) {
          setAccount(null);
          setBootstrapping(false);
        }
      }
    }

    bootstrap();
    return () => {
      mounted = false;
    };
  }, [applyTheme, loadWorkspaceData]);

  // Poll processing documents for authenticated workspace users
  useEffect(() => {
    if (isGuest) return;
    const activeIds = documents
      .filter((d) => !["completed", "failed", "deleted"].includes(d.status))
      .map((d) => d.id);
    if (activeIds.length === 0) return;

    const timer = setInterval(async () => {
      for (const docId of activeIds) {
        try {
          const st = await getDocumentStatus(docId);
          setDocuments((prev) =>
            prev.map((d) =>
              d.id === docId
                ? {
                    ...d,
                    status: st.status,
                    progressPct: st.progress_pct,
                    totalChunks: st.chunk_count,
                    strategy: st.chunking_strategy || d.strategy,
                    errorDetails: st.error_details,
                    selected: st.status === "completed" ? true : d.selected,
                  }
                : d
            )
          );
        } catch {
          // Ignore transient poll errors
        }
      }
    }, 1500);

    return () => clearInterval(timer);
  }, [documents, isGuest]);

  const refreshDriveFiles = useCallback(
    async (opts?: { folderId?: string; q?: string; append?: boolean; pageToken?: string }) => {
      if (isGuest) return;
      setDriveLoading(true);
      try {
        const dStatus = await getDriveStatus().catch(() => null);
        if (dStatus) {
          setDriveStatus(dStatus);
          if (!dStatus.connected) {
            setDriveFiles([]);
            setDriveBreadcrumbs([{ id: "root", name: "My Drive" }]);
            setDriveNextPageToken(null);
            return;
          }
        }
        const targetFolder = opts?.folderId ?? (driveFolderId || "root");
        const targetQuery = opts?.q ?? driveSearchQuery;
        const res = await listGoogleDriveFiles({
          folderId: targetFolder,
          q: targetQuery || undefined,
          pageToken: opts?.pageToken,
        });
        setDriveFiles((prev) => (opts?.append ? [...prev, ...(res.files || [])] : res.files || []));
        setDriveBreadcrumbs(
          res.breadcrumbs?.length ? res.breadcrumbs : [{ id: "root", name: "My Drive" }]
        );
        setDriveNextPageToken(res.next_page_token || null);
      } catch (err: any) {
        setGlobalError(err.message || "Failed to query Google Drive");
      } finally {
        setDriveLoading(false);
      }
    },
    [driveFolderId, driveSearchQuery, isGuest]
  );

  const handleConnectDriveOAuth = async (switchAccount = false) => {
    setGlobalError(null);
    try {
      const { auth_url } = await getDriveOAuthUrl({
        redirectTo: activeTab === "settings" ? "/?tab=settings" : "/?tab=documents",
        switchAccount,
      });
      window.location.href = auth_url;
    } catch (err: any) {
      setGlobalError(err?.message || "Failed to initiate Google Drive connection");
    }
  };

  const handleDisconnectDrive = async () => {
    setGlobalError(null);
    try {
      const st = await disconnectDriveConnector();
      setDriveStatus(st);
      setDriveFiles([]);
      setDriveNextPageToken(null);
      const updatedProfile = await fetchAccountProfile().catch(() => null);
      if (updatedProfile) setAccount(updatedProfile);
    } catch (err: any) {
      setGlobalError(err?.message || "Failed to disconnect Google Drive");
    }
  };

  const loadTelemetry = useCallback(async () => {
    if (isGuest) return;
    const [s, t, ds, r, historyStats, gs] = await Promise.all([
      fetchObservabilityStats().catch(() => null),
      fetchRecentTraces(25).catch(() => []),
      listEvalDatasets().catch(() => []),
      listEvalRuns().catch(() => []),
      fetchEvaluationHistoryStats().catch(() => null),
      fetchGuestEvalDataset().catch(() => []),
    ]);
    setStats(s);
    setTraces(t);
    setDatasets(ds);
    setRuns(r);
    setEvaluationHistoryStats(historyStats);
    setGoldenSamples(gs);
  }, [isGuest]);

  useEffect(() => {
    if (bootstrapping) return;
    if (isGuest) {
      if (activeTab === "eval") {
        fetchGuestEvalDataset()
          .then(setGoldenSamples)
          .catch(() => {});
        if (!benchmarkReport && !benchmarkLoading && !autoBenchStartedRef.current) {
          autoBenchStartedRef.current = true;
          setBenchmarkLoading(true);
          runGuestEvaluationBenchmark(["eval-rag-001"])
            .then(setBenchmarkReport)
            .catch(() => {})
            .finally(() => setBenchmarkLoading(false));
        }
      }
      return;
    }
    if (activeTab === "documents") refreshDriveFiles();
    if (activeTab === "eval") loadTelemetry();
  }, [activeTab, bootstrapping, isGuest, refreshDriveFiles, loadTelemetry, benchmarkReport, benchmarkLoading]);

  useEffect(() => {
    if (isGuest || activeTab !== "eval" || benchmarkLoading) return;
    const activeRun = runs.find((run) => run.status === "queued" || run.status === "running");
    if (!activeRun || activeEvaluationRunId === activeRun.id) return;
    setBenchmarkLoading(true);
    setActiveEvaluationRunId(activeRun.id);
    void watchEvaluationRun(activeRun.id, (progress) => {
      setBenchmarkProgress(progress);
    }).then(async (report) => {
      setBenchmarkReport(report);
      setBenchmarkProgress(report);
      setActiveEvaluationRunId(null);
      await loadTelemetry();
    }).catch((err: any) => {
      setGlobalError(err?.message || "Could not reconnect to the evaluation run.");
    }).finally(() => {
      setBenchmarkLoading(false);
    });
  }, [activeEvaluationRunId, activeTab, benchmarkLoading, isGuest, loadTelemetry, runs]);

  const handleSelectTab = useCallback((tab: ActiveTab) => {
    setActiveTab(tab);
  }, []);

  useEffect(() => {
    if (previousTabRef.current === activeTab) return;

    if (returningToPreviousTabRef.current) {
      returningToPreviousTabRef.current = false;
    } else {
      tabHistoryRef.current.push(previousTabRef.current);
      if (tabHistoryRef.current.length > 30) tabHistoryRef.current.shift();
    }

    previousTabRef.current = activeTab;
  }, [activeTab]);

  const handleBack = () => {
    const previousTab = tabHistoryRef.current.pop();
    if (!previousTab) return;
    returningToPreviousTabRef.current = true;
    setActiveTab(previousTab);
  };

  const handleSelectWorkspace = async (wsId: string) => {
    if (isGuest) return;
    setActiveWorkspaceId(wsId);
    await loadWorkspaceData(wsId);
  };

  const handleCreateWorkspace = async (name: string) => {
    if (isGuest) return;
    const created = await createWorkspace(name);
    setWorkspaces((prev) => [...prev, created]);
    await handleSelectWorkspace(created.id);
  };

  const handleDeleteWorkspace = async (wsId: string) => {
    if (isGuest) return;
    await deleteWorkspace(wsId);
    const remaining = workspaces.filter((w) => w.id !== wsId);
    setWorkspaces(remaining);
    if (wsId === activeWorkspaceId && remaining[0]) {
      await handleSelectWorkspace(remaining[0].id);
    }
  };

  const handleUploadFiles = async (
    files: FileList,
    chunkStrat: ChunkingStrategy = "recursive",
    throwOnError = false
  ) => {
    setGlobalError(null);
    const MAX_UPLOAD_MB = 50;
    const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;

    const fileList = Array.from(files);
    for (const file of fileList) {
      if (file.size > MAX_UPLOAD_BYTES) {
        const actualMb = (file.size / (1024 * 1024)).toFixed(1);
        const msg = `File '${file.name}' (${actualMb} MB) exceeds maximum allowed size (${MAX_UPLOAD_MB} MB).`;
        setGlobalError(msg);
        if (throwOnError) throw new Error(msg);
        return;
      }
    }

    if (isGuest) {
      const gid = getGuestSessionId();
      setGuestUploading(true);
      try {
        for (const file of fileList) {
          const uploaded = await guestUploadDocument(file, gid, chunkStrat);
          setDocuments((prev) => [
            {
              id: uploaded.document_id,
              workspaceId: gid,
              filename: uploaded.filename,
              fileType: uploaded.file_type,
              fileSizeBytes: uploaded.file_size_bytes,
              source: "local",
              totalChunks: uploaded.total_chunks,
              selected: true,
              strategy: chunkStrat,
              status: "completed",
              progressPct: 100,
            },
            ...prev,
          ]);
        }
      } catch (err: any) {
        const msg = err.message || "Temporary guest file upload failed.";
        setGlobalError(msg);
        if (throwOnError) throw err;
      } finally {
        setGuestUploading(false);
      }
      return;
    }

    let firstError: Error | null = null;
    for (const file of fileList) {
      try {
        await uploadDocument(
          file,
          chunkStrat,
          activeWorkspaceId || undefined,
          account?.preferences.default_chunk_size || 500,
          true
        );
      } catch (err: any) {
        const msg = err.message || `Upload failed for ${file.name}`;
        setGlobalError(msg);
        if (!firstError) firstError = err instanceof Error ? err : new Error(msg);
      }
    }
    if (activeWorkspaceId) {
      setDocuments(await listDocuments(activeWorkspaceId));
    }
    if (firstError && throwOnError) {
      throw firstError;
    }
  };

  const handleDeleteDocument = async (docId: string) => {
    if (isGuest) {
      await guestDeleteDocument(docId, getGuestSessionId());
      setDocuments((prev) => prev.filter((d) => d.id !== docId));
      return;
    }
    await deleteDocument(docId);
    setDocuments((prev) => prev.filter((d) => d.id !== docId));
  };

  const handleClearGuestSession = async () => {
    if (!isGuest) return;
    const gid = getGuestSessionId();
    await guestClearSession(gid);
    setSessions([]);
    setActiveSessionId("");
    setDocuments([]);
    guestSessionRef.current = "";
  };

  const handleSelectSession = async (convId: string) => {
    setSelectedContext("");
    setActiveSessionId(convId);
    setActiveTab("ask");
    if (sessions.find((session) => session.id === convId)?.isUnread) {
      setSessions((prev) => prev.map((session) => session.id === convId ? { ...session, isUnread: false } : session));
      void updateConversationState(convId, { is_unread: false }).catch(() => {});
    }
    if (isGuest || convId === streamingConvIdRef.current) return;
    const msgs = await getConversationMessages(convId).catch(() => []);
    if (convId === streamingConvIdRef.current) return;
    setSessions((prev) =>
      prev.map((s) =>
        s.id === convId
          ? {
              ...s,
              messages: msgs.map((m: any) => ({
                id: m.id,
                role: m.role,
                content: m.content,
                createdAt: m.created_at,
                responseMeta:
                  m.role === "assistant"
                    ? {
                        answer: m.content,
                        conversation_id: m.conversation_id,
                        sources: m.sources || [],
                        citations: m.citations || [],
                        guardrails: m.guardrails || null,
                        model: "groq",
                        conversation_mode: m.conversation_mode || "rag",
                        retrieval_count: (m.sources || []).length,
                        strategy_used: m.strategy_used || "hybrid",
                        query_mode_used: m.query_mode_used || "rewrite",
                        sub_queries: [],
                        execution_trace: m.execution_trace || [],
                        suggested_follow_ups: [],
                        execution_time_ms: m.latency_ms || 0,
                        trace_id: m.trace_id,
                      }
                    : undefined,
              })),
            }
          : s
      )
    );
  };

  // New Chat cleanly returns Ask to the original hero landing state
  const handleNewSession = () => {
    setSelectedContext("");
    setActiveSessionId("");
    setQuery("");
    setGreetingSessionKey(`draft-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`);
    setActiveTab("ask");
  };

  const handleAskAboutSelection = (text: string) => {
    setSelectedContext(text);
    setActiveTab("ask");
    setQuery("");
    requestAnimationFrame(() => {
      document.querySelector<HTMLTextAreaElement>(".prompt-capsule textarea")?.focus();
    });
  };

  const handleSubmitQuery = async (
    overridePrompt?: string,
    options: {
      replaceMessageId?: string;
      historyOverride?: { role: "user" | "assistant"; content: string }[];
      selectedContext?: string;
    } = {}
  ) => {
    const promptText = (overridePrompt ?? query).trim();
    const contextText = options.selectedContext;
    if (!promptText || isLoading || (submittingRef.current && !options.replaceMessageId)) return;
    submittingRef.current = true;
    setGlobalError(null);
    setIsLoading(true);

    let targetConvId = activeSessionId;
    const userMsgId = `u-${Date.now()}`;
    const assistantMsgId = `a-${Date.now() + 1}`;
    const messageCreatedAt = new Date().toISOString();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    const userMsg: ChatThreadItem = {
      id: userMsgId,
      role: "user",
      content: promptText,
      selectedContext: contextText,
      createdAt: messageCreatedAt,
    };
    const assistantPlaceholder: ChatThreadItem = {
      id: assistantMsgId,
      role: "assistant",
      content: "",
      createdAt: messageCreatedAt,
      streamStage: "Understanding your request...",
      streamStageId: "request_received",
    };
    const existingHistory = options.historyOverride ?? (sessions.find((s) => s.id === targetConvId)?.messages || [])
      .filter((m) => !m.errorMessage && m.content.trim())
      .slice(-8)
      .map((m) => ({ role: m.role, content: m.content }));

    try {
      const needsNewConversation = (!targetConvId || targetConvId === "draft") && !options.replaceMessageId;
      if (needsNewConversation) {
        const pendingId = `${isGuest ? "temp" : "pending"}-${Date.now()}`;
        targetConvId = pendingId;
        setSessions((prev) => [
          {
            id: pendingId,
            title: promptText.slice(0, 56),
            messages: [userMsg, assistantPlaceholder],
            updatedAt: messageCreatedAt,
          },
          ...prev,
        ]);
        setActiveSessionId(targetConvId);
      } else {
        setSessions((prev) =>
          prev.map((s) =>
            s.id === targetConvId
              ? {
                  ...s,
                  title: options.replaceMessageId ? s.title : s.messages.length === 0 ? promptText.slice(0, 60) : s.title,
                  messages: options.replaceMessageId
                    ? [
                        ...s.messages.slice(0, s.messages.findIndex((message) => message.id === options.replaceMessageId) + 1)
                          .map((message) => message.id === options.replaceMessageId ? { ...message, content: promptText } : message),
                        assistantPlaceholder,
                      ]
                    : [...s.messages, userMsg, assistantPlaceholder],
                }
              : s
          )
        );
      }
      streamingConvIdRef.current = targetConvId;
      setStreamingMessageId(assistantMsgId);
      if (!overridePrompt) setQuery("");
      if (contextText) setSelectedContext("");
      setActiveTab("ask");
      setBackendOnline(true);

      if (needsNewConversation && !isGuest) {
        const pendingId = targetConvId;
        const created = await createConversation(
          promptText.slice(0, 64),
          activeWorkspaceId || undefined
        );
        targetConvId = created.id;
        setSessions((prev) => prev.map((s) => s.id === pendingId
          ? { ...s, id: created.id, workspaceId: created.workspace_id, title: created.title, updatedAt: created.updated_at }
          : s));
        setActiveSessionId(created.id);
        streamingConvIdRef.current = created.id;
      }

      const onlyOneDoc = selectedFiles.length === 1 ? selectedFiles[0].id : undefined;

      const updateAssistantStage = (stageMsg: string, stageId: string) => {
        setSessions((prev) =>
          prev.map((s) =>
            s.id === targetConvId
              ? {
                  ...s,
                  messages: s.messages.map((m) =>
                    m.id === assistantMsgId
                      ? { ...m, streamStage: stageMsg, streamStageId: stageId }
                      : m
                  ),
                }
              : s
          )
        );
      };

      const updateAssistantContent = (visibleText: string) => {
        setSessions((prev) =>
          prev.map((s) =>
            s.id === targetConvId
              ? {
                  ...s,
                  messages: s.messages.map((m) =>
                    m.id === assistantMsgId ? { ...m, content: visibleText } : m
                  ),
                }
              : s
          )
        );
      };

      let activeStreamer: SmoothTextStreamer | null = null;

      try {
        if (isGuest) {
          let latestSources: any[] = [];
          let latestCitations: any[] = [];
          let pendingGuestMeta: any = null;
          const streamer = createSmoothTextStreamer({
            signal: controller.signal,
            onUpdate: updateAssistantContent,
          });
          activeStreamer = streamer;

          await guestStreamChatCompletion(
            {
              guestSessionId: getGuestSessionId(),
              message: promptText,
              selectedContext: contextText,
              history: existingHistory,
              strategy,
              queryMode,
              topK,
              documentId: onlyOneDoc,
              signal: controller.signal,
            },
            {
              onStatus: (st) => updateAssistantStage(st.message, st.stage),
              onToken: (delta) => streamer.push(delta),
              onSources: (payload) => {
                latestSources = payload.sources || [];
                latestCitations = payload.citations || [];
              },
              onMetadata: (meta) => {
                pendingGuestMeta = meta;
              },
              onDone: () => {
                streamer.markStreamEnded();
              },
              onError: (errMsg) => {
                streamer.abort();
                throw new Error(errMsg);
              },
            }
          );

          await streamer.waitUntilDrained();

          if (!controller.signal.aborted && pendingGuestMeta) {
            const meta = pendingGuestMeta;
            const fullAnswer = streamer.getFullText();
            const execTrace: string[] = meta.execution_trace || ["mode:ephemeral_guest"];
            const latencyMs: number = Number(meta.latency_ms || 0);

            // Extract explicit durations from steps (excluding cumulative 10.response_delivered)
            const rawTimes = execTrace.map((step) => {
              if (step.startsWith("10.response_delivered") || step.startsWith("mode:") || step.startsWith("1.request_received")) {
                return null;
              }
              const m = /:([\d.]+)ms\b/.exec(step);
              return m ? Number(m[1]) : null;
            });

            const measuredSum = rawTimes.reduce<number>((sum, val) => sum + (val ?? 0), 0);
            const unmeasuredSteps = execTrace.filter((s, idx) => rawTimes[idx] === null && !s.startsWith("10.response_delivered"));
            const remainingMs = Math.max(0, latencyMs - measuredSum);

            // Assign realistic step times: metadata steps take ~1-2ms, generation/retrieval steps take the bulk
            const computedSpans = execTrace.map((step, idx) => {
              let dur = rawTimes[idx];
              if (dur === null) {
                const isMeta = step.startsWith("mode:") || step.startsWith("1.request_received") || step.startsWith("route:") || step.startsWith("10.response_delivered");
                if (isMeta) {
                  dur = Math.min(2.0, Math.max(0.5, latencyMs * 0.005));
                } else {
                  const heavyCount = Math.max(1, unmeasuredSteps.filter((s) => !s.startsWith("mode:") && !s.startsWith("1.request_received") && !s.startsWith("route:")).length);
                  dur = Math.max(5.0, remainingMs / heavyCount);
                }
              }
              return {
                span_id: `${idx}`,
                name: step,
                span_type: "langgraph_node",
                duration_ms: Math.round(dur * 10) / 10,
                level: "DEFAULT" as const,
              };
            });

            setGuestTraces((prev) => [
              ...prev.slice(-19),
              {
                trace_id: meta.request_id || `guest-${Date.now().toString(36)}`,
                name: `guest_${meta.conversation_mode || "rag"}`,
                session_id: getGuestSessionId(),
                user_id: "guest",
                start_time: new Date().toISOString(),
                total_duration_ms: latencyMs,
                spans: computedSpans,
                token_usage: {
                  prompt_tokens: 0,
                  completion_tokens: 0,
                  total_tokens: 0,
                  estimated_cost_usd: 0,
                },
              },
            ]);
            setSessions((prev) =>
              prev.map((s) =>
                s.id === targetConvId
                  ? {
                      ...s,
                      messages: s.messages.map((m) =>
                        m.id === assistantMsgId
                          ? {
                              ...m,
                              content: fullAnswer,
                              responseMeta: {
                                answer: fullAnswer,
                                conversation_id: targetConvId,
                                sources: latestSources,
                                citations: meta.citations || latestCitations,
                                guardrails: meta.guardrails || null,
                                model: meta.model || "groq",
                                conversation_mode: meta.conversation_mode || "rag",
                                retrieval_count: latestSources.length,
                                strategy_used: meta.strategy || strategy,
                                query_mode_used: meta.query_mode || queryMode,
                                sub_queries: [],
                                execution_trace: meta.execution_trace || ["mode:ephemeral_guest"],
                                suggested_follow_ups: [],
                                execution_time_ms: meta.latency_ms || 0,
                              },
                            }
                          : m
                      ),
                    }
                  : s
              )
            );
          }
        } else {
          const useStream = account?.preferences.enable_streaming ?? true;
          if (useStream) {
            let latestSources: any[] = [];
            let latestCitations: any[] = [];
            let pendingAuthMeta: any = null;
            const streamer = createSmoothTextStreamer({
              signal: controller.signal,
              onUpdate: updateAssistantContent,
            });
            activeStreamer = streamer;

            await streamChatCompletion(
              {
                message: promptText,
                selectedContext: contextText,
                conversationId: targetConvId,
              workspaceId: sessions.find((s) => s.id === targetConvId)?.workspaceId || activeWorkspaceId || undefined,
                history: existingHistory,
              replaceMessageId: options.replaceMessageId,
                strategy,
                queryMode,
                topK,
                documentId: onlyOneDoc,
                signal: controller.signal,
              },
              {
                onStatus: (st) => updateAssistantStage(st.message, st.stage),
                onToken: (delta) => streamer.push(delta),
                onSources: (payload) => {
                  latestSources = payload.sources || [];
                  latestCitations = payload.citations || [];
                },
                onMetadata: (meta) => {
                  pendingAuthMeta = meta;
                },
                onDone: () => {
                  streamer.markStreamEnded();
                },
                onError: (errMsg) => {
                  streamer.abort();
                  throw new Error(errMsg);
                },
              }
            );

            await streamer.waitUntilDrained();

            if (!controller.signal.aborted && pendingAuthMeta) {
              const meta = pendingAuthMeta;
              const fullAnswer = streamer.getFullText();
              setSessions((prev) =>
                prev.map((s) =>
                  s.id === targetConvId
                    ? {
                        ...s,
                        messages: s.messages.map((m) =>
                          m.id === assistantMsgId
                            ? {
                                ...m,
                                content: fullAnswer,
                                responseMeta: {
                                  answer: fullAnswer,
                                  conversation_id: targetConvId,
                                  sources: latestSources,
                                  citations: meta.citations || latestCitations,
                                  guardrails: meta.guardrails || null,
                                  model: meta.model || "groq",
                                  conversation_mode: meta.conversation_mode || "rag",
                                  retrieval_count: latestSources.length,
                                  strategy_used: meta.strategy || strategy,
                                  query_mode_used: meta.query_mode || queryMode,
                                  rewritten_query: meta.rewritten_query,
                                  sub_queries: meta.sub_queries || [],
                                  execution_trace: meta.execution_trace || [],
                                  suggested_follow_ups: meta.suggested_follow_ups || [],
                                  execution_time_ms: meta.latency_ms || 0,
                                  trace_id: meta.trace_id,
                                  experiment_id: meta.experiment_id,
                                  variant_name: meta.variant_name,
                                },
                              }
                            : m
                        ),
                      }
                    : s
                )
              );
            }
          } else {
            const resp = await sendChatCompletion({
              message: promptText,
              selectedContext: contextText,
              conversationId: targetConvId,
              workspaceId: sessions.find((s) => s.id === targetConvId)?.workspaceId || activeWorkspaceId || undefined,
              history: existingHistory,
              replaceMessageId: options.replaceMessageId,
              strategy,
              queryMode,
              topK,
              documentId: onlyOneDoc,
              signal: controller.signal,
            });
            setSessions((prev) =>
              prev.map((s) =>
                s.id === targetConvId
                  ? {
                      ...s,
                      messages: s.messages.map((m) =>
                        m.id === assistantMsgId ? { ...m, content: resp.answer, responseMeta: resp } : m
                      ),
                    }
                  : s
              )
            );
          }
        }
      } finally {
        activeStreamer?.abort();
      }
    } catch (err: any) {
      const cancelled = err?.name === "AbortError";
      const errText = err?.message || "Chat completion failed.";
      if (!cancelled && /cannot connect|connection|refused|offline/i.test(errText)) {
        setBackendOnline(false);
        setGlobalError(errText);
      }

      if (!targetConvId || targetConvId === "draft") {
        setGlobalError(errText);
      } else {
        setSessions((prev) =>
          prev.map((s) =>
            s.id === targetConvId
              ? {
                  ...s,
                  messages: s.messages.map((m) =>
                    m.id === assistantMsgId && (!cancelled || !m.content)
                      ? {
                          ...m,
                          errorMessage: cancelled
                            ? "Generation cancelled by user."
                            : errText,
                        }
                      : m
                  ),
                }
              : s
          )
        );
      }
    } finally {
      submittingRef.current = false;
      abortControllerRef.current = null;
      streamingConvIdRef.current = null;
      setStreamingMessageId(null);
      setIsLoading(false);
    }
  };

  const handleEditMessage = async (messageId: string, content: string) => {
    if (isLoading || submittingRef.current) throw new Error("Wait for the current response to finish before editing.");
    const session = sessions.find((item) => item.id === activeSessionId);
    if (!session || !activeSessionId) throw new Error("Open a conversation before editing a message.");
    const messageIndex = session.messages.findIndex((message) => message.id === messageId && message.role === "user");
    if (messageIndex < 0) throw new Error("This message is no longer available.");
    const history = session.messages.slice(0, messageIndex)
      .filter((message) => !message.errorMessage && message.content.trim())
      .slice(-8)
      .map((message) => ({ role: message.role, content: message.content }));
    const selectedContextForMessage = session.messages[messageIndex].selectedContext;
    submittingRef.current = true;
    try {
      if (!isGuest) await editConversationMessage(activeSessionId, messageId, content);
      void handleSubmitQuery(content, {
        replaceMessageId: messageId,
        historyOverride: history,
        selectedContext: selectedContextForMessage,
      });
    } catch (error) {
      submittingRef.current = false;
      throw error;
    }
  };

  const handleUpdateConversationState = async (
    id: string,
    state: { is_pinned?: boolean; is_unread?: boolean; is_archived?: boolean }
  ) => {
    const previous = sessions.find((item) => item.id === id);
    if (!previous) return;
    const next = {
      isPinned: state.is_pinned ?? previous.isPinned,
      isUnread: state.is_unread ?? previous.isUnread,
      isArchived: state.is_archived ?? previous.isArchived,
      pinnedAt: state.is_pinned === undefined
        ? previous.pinnedAt
        : state.is_pinned ? new Date().toISOString() : null,
    };
    setSessions((items) => items.map((item) => item.id === id ? { ...item, ...next } : item));
    try {
      const updated = await updateConversationState(id, state);
      if (state.is_pinned !== undefined) {
        setSessions((items) => items.map((item) =>
          item.id === id ? { ...item, pinnedAt: updated.pinned_at || null } : item
        ));
      }
    } catch (error) {
      setSessions((items) => items.map((item) => item.id === id ? { ...item, ...previous } : item));
      throw error;
    }
  };

  const handleSavePreferences = async (newPrefs: RagvionPreferences) => {
    if (isGuest) return;
    const updated = await saveUserPreferences(newPrefs);
    setAccount(updated);
    applyTheme(updated.preferences.theme);
    setStrategy(updated.preferences.default_retrieval_strategy);
    setQueryMode(updated.preferences.default_query_mode);
    setTopK(updated.preferences.default_top_k);
  };

  const handleSelectTheme = async (nextTheme: ThemeMode) => {
    applyTheme(nextTheme);
    if (account) {
      await handleSavePreferences({ ...account.preferences, theme: nextTheme }).catch(() => {});
    }
  };

  const handleUploadAvatar = async (file: File) => {
    if (isGuest) return;
    const updated = await uploadUserAvatar(file);
    setAccount(updated);
  };

  const handleRemoveAvatar = async () => {
    if (isGuest) return;
    const updated = await removeUserAvatar();
    setAccount(updated);
  };

  const handleToggleSidebarCollapse = () => {
    setSidebarCollapsed((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem("ragvion_sidebar_collapsed", String(next));
      } catch {}
      return next;
    });
  };

  const handleSearchSessions = useCallback(
    (q: string) => {
      setSessionSearch(q);
      if (searchDebounceRef.current) {
        clearTimeout(searchDebounceRef.current);
      }
      if (isGuest) {
        setIsSearchingSessions(false);
        return;
      }

      const seq = ++searchSeqRef.current;
      const delay = q.trim() ? 160 : 0;
      setIsSearchingSessions(Boolean(q.trim()));

      searchDebounceRef.current = setTimeout(async () => {
        try {
          const convs = await listConversations(activeWorkspaceId || undefined, q.trim() || undefined);
          if (seq !== searchSeqRef.current) return;
          setSessions((prev) =>
            convs.map((c: any) => ({
              id: c.id,
              workspaceId: c.workspace_id,
              title: c.title,
              messages: prev.find((p) => p.id === c.id)?.messages || [],
              updatedAt: c.updated_at,
              isPinned: Boolean(c.is_pinned),
              isUnread: Boolean(c.is_unread),
              isArchived: Boolean(c.is_archived),
      pinnedAt: c.pinned_at || null,
            }))
          );
        } catch {
          // Keep existing filtered client results if network request fails
        } finally {
          if (seq === searchSeqRef.current) {
            setIsSearchingSessions(false);
          }
        }
      }, delay);
    },
    [isGuest, activeWorkspaceId]
  );

  const handleCloseSearchModal = useCallback(() => {
    setSearchModalOpen(false);
    if (sessionSearch) {
      handleSearchSessions("");
    }
  }, [sessionSearch, handleSearchSessions]);

  useEffect(() => {
    const onGlobalKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (searchModalOpen) {
          handleCloseSearchModal();
        } else {
          setSearchModalOpen(true);
        }
      }
    };
    window.addEventListener("keydown", onGlobalKey);
    return () => window.removeEventListener("keydown", onGlobalKey);
  }, [searchModalOpen, handleCloseSearchModal]);

  const handleSignOut = async () => {
    await authLogout();
    setAccount(null);
    setWorkspaces([]);
    setActiveWorkspaceId("");
    setDocuments([]);
    setSessions([]);
    setActiveSessionId("");
    setActiveTab("ask");
  };

  const handleDeleteAccount = async () => {
    await deleteUserAccount();
    setAccount(null);
    setWorkspaces([]);
    setDocuments([]);
    setSessions([]);
    router.replace("/auth?mode=login");
  };

  return (
    <div className="h-[100dvh] w-full flex overflow-hidden bg-alabaster text-ink">
      {/* Persistent Claude-Inspired Left Sidebar + Mobile Drawer */}
      <Sidebar
        collapsed={sidebarCollapsed}
        onToggleCollapse={handleToggleSidebarCollapse}
        mobileOpen={mobileDrawerOpen}
        onCloseMobile={() => setMobileDrawerOpen(false)}
        activeTab={activeTab}
        onSelectTab={handleSelectTab}
        onNewChat={handleNewSession}
        onOpenSearch={() => setSearchModalOpen(true)}
        documentCount={selectedFiles.length}
        sessions={sessions}
        activeSessionId={activeSessionId}
        isLanding={activeSession.messages.length === 0}
        onSelectSession={handleSelectSession}
        onRenameSession={async (id, title) => {
          await renameConversation(id, title);
          setSessions((prev) => prev.map((s) => (s.id === id ? { ...s, title } : s)));
        }}
        onUpdateSessionState={handleUpdateConversationState}
        onDeleteSession={async (id) => {
          await deleteConversation(id);
          setSessions((prev) => prev.filter((s) => s.id !== id));
          if (activeSessionId === id) setActiveSessionId("");
        }}
        onClearGuestSession={handleClearGuestSession}
        isGuest={isGuest}
        userName={account?.name || ""}
        userEmail={account?.email || ""}
        avatarUrl={account?.avatar_url}
        onSignOut={handleSignOut}
      />

      {/* Right Main Workspace */}
      <div className="flex-1 min-w-0 min-h-0 flex flex-col overflow-hidden">
        {/* Compact Mobile-Only Header (< 768px) */}
        <header className="md:hidden shrink-0 h-13 px-3 flex items-center justify-between border-b border-[var(--border-subtle)] bg-sidebar/75 backdrop-blur-sm">
          <button
            type="button"
            onClick={() => setMobileDrawerOpen(true)}
            aria-label="Open navigation menu"
            className="w-9 h-9 rounded-lg flex items-center justify-center text-ink hover:bg-[var(--surface-hover)] cursor-pointer"
          >
            <Menu className="w-5 h-5" />
          </button>
          <div className="min-w-0 flex-1 px-2 flex justify-center">
            {activeTab !== "ask" ? (
              <button
                type="button"
                onClick={handleBack}
                className="inline-flex h-9 max-w-full items-center gap-1.5 rounded-lg px-2 text-[13px] font-medium text-ink hover:bg-[var(--surface-hover)]"
              >
                <ArrowLeft className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span className="truncate">Back</span>
              </button>
            ) : activeSessionId ? (
              <span
                title={activeSession.title}
                className="max-w-full text-center text-[13px] font-medium text-ink truncate"
              >
                {activeSession.title || "Conversation"}
              </span>
            ) : (
              <RagvionLogo showWordmark size="sm" className="scale-[0.9]" />
            )}
          </div>
          <button
            type="button"
            onClick={handleNewSession}
            aria-label="New chat"
            className="w-9 h-9 rounded-lg flex items-center justify-center text-ink hover:bg-[var(--surface-hover)] cursor-pointer"
          >
            <Plus className="w-5 h-5" />
          </button>
        </header>

        {activeTab !== "ask" && (
          <div className="hidden md:flex h-12 shrink-0 items-center px-6 border-b border-[var(--border-subtle)]">
            <button
              type="button"
              onClick={handleBack}
              className="inline-flex h-9 items-center gap-2 rounded-lg px-3 text-sm font-medium text-secondary transition hover:bg-[var(--surface-hover)] hover:text-ink"
            >
              <ArrowLeft className="h-4 w-4" aria-hidden="true" />
              <span>Back</span>
            </button>
          </div>
        )}

        {!backendOnline && !globalError && (
          <div className="shrink-0 max-w-4xl w-full mx-auto px-4 pt-3">
            <div className="px-3.5 py-2 rounded-xl bg-amber-500/10 border border-amber-500/25 text-xs text-amber-400 flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>Backend API unreachable on port 8001. Check server status and retry.</span>
            </div>
          </div>
        )}

        {globalError && (
          <div className="shrink-0 max-w-4xl w-full mx-auto px-4 pt-3">
            <div className="p-3 rounded-xl bg-red-500/10 border border-red-500/25 text-xs text-red-400 flex items-start justify-between gap-3">
              <span className="flex items-start gap-2 min-w-0 flex-1 [overflow-wrap:anywhere]">
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{globalError}</span>
              </span>
              <button type="button" onClick={() => setGlobalError(null)} className="underline cursor-pointer shrink-0">
                Dismiss
              </button>
            </div>
          </div>
        )}

        {activeTab === "ask" && (
          <UnifiedAskView
            isGuest={isGuest}
            activeSession={activeSession}
            greetingSessionKey={greetingSessionKey}
            initialGreeting={initialGreeting}
            documents={documents}
            onToggleDocument={(id) =>
              setDocuments((prev) => prev.map((d) => (d.id === id ? { ...d, selected: !d.selected } : d)))
            }
            query={query}
            onChangeQuery={setQuery}
            onSubmitQuery={handleSubmitQuery}
            selectedContext={selectedContext}
            onClearSelectedContext={() => setSelectedContext("")}
            onAskAboutSelection={handleAskAboutSelection}
            onStopGeneration={() => abortControllerRef.current?.abort()}
            onRetryPrompt={(prompt, userMessageId) =>
              userMessageId ? handleEditMessage(userMessageId, prompt) : handleSubmitQuery(prompt)
            }
            onEditMessage={handleEditMessage}
            isLoading={isLoading}
            streamingMessageId={streamingMessageId}
            onFeedback={async ({ messageId, responseId, score, question, answer, reason, comment }) => {
              if (!responseId) throw new Error("The response reference is missing. Please refresh this chat and try again.");
              const previousScore = sessions
                .find((session) => session.id === activeSessionId)
                ?.messages.find((message) => message.id === messageId)?.feedbackScore;
              setSessions((prev) =>
                prev.map((s) =>
                  s.id === activeSessionId
                    ? {
                        ...s,
                        messages: s.messages.map((m) =>
                          m.id === messageId ? { ...m, feedbackScore: score } : m
                        ),
                      }
                    : s
                )
              );
              try {
                if (isGuest) {
                  await submitGuestResponseFeedback({
                    guestSessionId: getGuestSessionId(), responseId, question, answer, score, reason, comment,
                  });
                } else {
                  await submitResponseFeedback({ responseId, score, reason, comment });
                }
              } catch (error) {
                setSessions((prev) =>
                  prev.map((s) => s.id === activeSessionId
                    ? { ...s, messages: s.messages.map((m) => m.id === messageId ? { ...m, feedbackScore: previousScore } : m) }
                    : s)
                );
                throw error;
              }
            }}
            onOpenDocuments={() => setActiveTab("documents")}
            onUploadLocalFiles={(fl) => handleUploadFiles(fl)}
            strategy={strategy}
            onChangeStrategy={setStrategy}
            queryMode={queryMode}
            onChangeQueryMode={setQueryMode}
            topK={topK}
            onChangeTopK={setTopK}
            userName={account?.name || ""}
            getGuestSessionId={getGuestSessionId}
          />
        )}

        {activeTab === "documents" && (
          <div className="flex-1 min-h-0 overflow-y-auto overscroll-contain">
            {isGuest ? (
              <div className="max-w-4xl w-full mx-auto px-5 md:px-10 py-8 md:py-12 space-y-6">
                <div>
                  <h1 className="font-serif text-3xl md:text-4xl font-light tracking-[-0.02em] text-ink m-0">
                    Temporary Guest <em className="italic">Documents</em>
                  </h1>
                  <p className="text-sm text-secondary mt-1.5 m-0">
                    Upload temporary files for this browser session (30-minute TTL, never saved to your database).
                  </p>
                </div>

                <div className="paper-card rounded-2xl p-6 space-y-4">
                  <input
                    ref={guestFileInputRef}
                    type="file"
                    multiple
                    accept=".pdf,.docx,.txt,.md,.markdown,.csv,.xlsx"
                    onChange={(e) => {
                      if (e.target.files) handleUploadFiles(e.target.files);
                    }}
                    className="hidden"
                  />
                  <button
                    type="button"
                    onClick={() => guestFileInputRef.current?.click()}
                    disabled={guestUploading}
                    className="w-full p-8 rounded-xl border border-dashed border-[var(--border-subtle)] bg-alabaster/60 hover:bg-alabaster flex flex-col items-center gap-2 cursor-pointer transition"
                  >
                    {guestUploading ? <Loader2 className="w-6 h-6 animate-spin" /> : <Upload className="w-6 h-6" />}
                    <span className="text-sm font-semibold text-ink">
                      {guestUploading ? "Indexing temporary file..." : "Upload Temporary PDF, DOCX, CSV, XLSX, TXT, or MD"}
                    </span>
                    <span className="text-xs text-muted">Isolated per guest tab &middot; cleared on refresh</span>
                  </button>

                  {documents.length > 0 && (
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2">
                      {documents.map((doc) => (
                        <div
                          key={doc.id}
                          className="p-3.5 rounded-xl bg-alabaster border border-[var(--border-subtle)] flex items-center justify-between gap-2"
                        >
                          <div className="flex items-center gap-2.5 min-w-0">
                            <FileText className="w-4 h-4 text-muted shrink-0" />
                            <div className="min-w-0">
                              <div className="text-sm font-semibold text-ink truncate">{doc.filename}</div>
                              <div className="text-[11px] font-mono text-muted">
                                {doc.totalChunks} chunks &middot; Ephemeral
                              </div>
                            </div>
                          </div>
                          <button
                            type="button"
                            onClick={() => handleDeleteDocument(doc.id)}
                            className="p-1.5 rounded-lg text-muted hover:text-red-500 cursor-pointer"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div className="paper-card rounded-2xl p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                  <div>
                    <h2 className="text-base font-semibold text-ink m-0">
                      Want Permanent Knowledge Bases &amp; Google Drive Sync?
                    </h2>
                    <p className="text-xs text-secondary mt-1 m-0">
                      Open the account menu at the bottom of the left sidebar and click{" "}
                      <strong className="text-ink font-medium">Sign in</strong> to persist documents across restarts, manage workspaces, and sync folders from Google Drive.
                    </p>
                  </div>
                </div>
              </div>
            ) : (
              <VaultView
                workspaces={workspaces}
                activeWorkspaceId={activeWorkspaceId}
                onSelectWorkspace={handleSelectWorkspace}
                onCreateWorkspace={handleCreateWorkspace}
                onDeleteWorkspace={handleDeleteWorkspace}
                documents={documents}
                onToggleDocument={(id) =>
                  setDocuments((prev) => prev.map((d) => (d.id === id ? { ...d, selected: !d.selected } : d)))
                }
                onUploadFiles={(files, strat) => handleUploadFiles(files, strat, true)}
                onRechunkDocuments={async (docIds, strat) => {
                  setGlobalError(null);
                  for (const id of docIds) {
                    try {
                      await rechunkDocument(id, strat, true);
                      setDocuments((prev) =>
                        prev.map((d) =>
                          d.id === id
                            ? {
                                ...d,
                                strategy: strat,
                                status: "queued",
                                progressPct: 10,
                                totalChunks: 0,
                                errorDetails: null,
                              }
                            : d
                        )
                      );
                    } catch (err: any) {
                      setGlobalError(err?.message || "Failed to re-chunk document");
                    }
                  }
                }}
                defaultChunkStrategy={account?.preferences.default_chunking_strategy || "recursive"}
                onRetryDocument={async (docId) => {
                  await retryDocument(docId, true);
                  setDocuments((prev) =>
                    prev.map((d) =>
                      d.id === docId ? { ...d, status: "queued", progressPct: 10, errorDetails: null } : d
                    )
                  );
                }}
                onDeleteDocument={handleDeleteDocument}
                driveStatus={driveStatus}
                driveFiles={driveFiles}
                driveBreadcrumbs={driveBreadcrumbs}
                driveNextPageToken={driveNextPageToken}
                driveCurrentFolderId={driveFolderId}
                driveSearchQuery={driveSearchQuery}
                driveTestReport={driveTestReport}
                onConnectDrive={handleConnectDriveOAuth}
                onDisconnectDrive={handleDisconnectDrive}
                onOpenGooglePicker={async (strat) => {
                  setGlobalError(null);
                  try {
                    const cfg = await getDrivePickerConfig();
                    const picked = await openGoogleDrivePicker(cfg);
                    if (picked.length > 0) {
                      await batchImportGoogleDriveFiles({
                        fileIds: picked.map((p) => p.id),
                        workspaceId: activeWorkspaceId || undefined,
                        strategy: strat,
                      });
                      if (activeWorkspaceId) setDocuments(await listDocuments(activeWorkspaceId));
                      await refreshDriveFiles();
                    }
                  } catch (err: any) {
                    setGlobalError(err.message || "Google Picker failed");
                  }
                }}
                onBrowseDriveFolder={async (fid) => {
                  const target = fid || "root";
                  setDriveFolderId(target);
                  setDriveSearchQuery("");
                  await refreshDriveFiles({ folderId: target, q: "" });
                }}
                onSearchDrive={async (q) => {
                  setDriveSearchQuery(q);
                  await refreshDriveFiles({ folderId: driveFolderId, q });
                }}
                onLoadMoreDriveFiles={async () => {
                  if (driveNextPageToken) {
                    await refreshDriveFiles({ append: true, pageToken: driveNextPageToken });
                  }
                }}
                onBatchImportDriveFiles={async (fids, strat) => {
                  setGlobalError(null);
                  try {
                    await batchImportGoogleDriveFiles({
                      fileIds: fids,
                      workspaceId: activeWorkspaceId || undefined,
                      strategy: strat,
                    });
                    if (activeWorkspaceId) setDocuments(await listDocuments(activeWorkspaceId));
                    await refreshDriveFiles();
                  } catch (err: any) {
                    setGlobalError(err?.message || "Google Drive batch import failed");
                  }
                }}
                onTestDrive={async (fid) => {
                  setGlobalError(null);
                  try {
                    setDriveTestReport(await testDriveConnection(fid));
                  } catch (err: any) {
                    setGlobalError(err?.message || "Drive connection check failed");
                  }
                }}
                onUpdateDriveFolder={async (fid) => {
                  setGlobalError(null);
                  try {
                    const updated = await updateDriveFolder(fid, activeWorkspaceId || undefined);
                    const nextFolder = updated.folder_id || "root";
                    setDriveFolderId(nextFolder);
                    setDriveSearchQuery("");
                    await refreshDriveFiles({ folderId: nextFolder, q: "" });
                  } catch (err: any) {
                    setGlobalError(err?.message || "Failed to update pinned Drive folder");
                  }
                }}
                onSyncDrive={async (strat) => {
                  setGlobalError(null);
                  try {
                    await syncGoogleDrive({
                      folderId: driveFolderId && driveFolderId !== "root" ? driveFolderId : undefined,
                      workspaceId: activeWorkspaceId || undefined,
                      strategy: strat,
                    });
                    if (activeWorkspaceId) setDocuments(await listDocuments(activeWorkspaceId));
                    await refreshDriveFiles();
                  } catch (err: any) {
                    setGlobalError(err?.message || "Google Drive sync failed");
                  }
                }}
                onRefreshDrive={() => refreshDriveFiles()}
                onImportDriveFile={async (fid, strat) => {
                  setGlobalError(null);
                  setImportingId(fid);
                  try {
                    await importGoogleDriveFile(fid, strat);
                    if (activeWorkspaceId) setDocuments(await listDocuments(activeWorkspaceId));
                    await refreshDriveFiles();
                  } catch (err: any) {
                    setGlobalError(err?.message || "Google Drive file import failed");
                  } finally {
                    setImportingId(null);
                  }
                }}
                driveLoading={driveLoading}
                importingId={importingId}
              />
            )}
          </div>
        )}

        {activeTab === "eval" && (
          <div className="flex-1 min-h-0 overflow-y-auto overscroll-contain">
            <TelemetryView
              isGuest={isGuest}
              stats={stats}
              traces={isGuest ? guestTraces : traces}
              datasets={datasets}
              goldenSamples={goldenSamples}
              runs={runs}
              evaluationHistoryStats={evaluationHistoryStats}
              sessionEvaluations={sessions.flatMap((s) =>
                s.messages.flatMap((m, idx) => {
                  if (m.role !== "assistant" || !m.responseMeta) return [];
                  const prevUser = s.messages[idx - 1];
                  return [
                    {
                      id: m.id,
                      query: prevUser?.content || s.title || "Query",
                      strategy: m.responseMeta.strategy_used,
                      mode: m.responseMeta.conversation_mode || "rag",
                      groundingScore: m.responseMeta.guardrails?.grounding_score ?? null,
                      isGrounded: m.responseMeta.guardrails?.is_grounded ?? null,
                      risk: m.responseMeta.guardrails?.hallucination_risk || "low",
                      citationsCount: m.responseMeta.citations?.length || 0,
                      latencyMs: m.responseMeta.execution_time_ms || 0,
                    },
                  ];
                })
              )}
              benchmarkReport={benchmarkReport}
              benchmarkProgress={benchmarkProgress}
              onRunBenchmark={async (dsId) => {
                const previousRunIds = new Set(runs.map((run) => run.id));
                setGlobalError(null);
                setBenchmarkLoading(true);
                try {
                  if (isGuest) {
                    const rep = await runGuestEvaluationBenchmark();
                    setBenchmarkReport(rep);
                  } else {
                    const rep = await runEvaluationBenchmark(dsId, activeWorkspaceId || undefined, (progress) => {
                      setBenchmarkProgress(progress);
                      if (progress.status === "queued" || progress.status === "running") setActiveEvaluationRunId(progress.benchmark_id);
                    });
                    setBenchmarkReport(rep);
                    setBenchmarkProgress(rep);
                    setActiveEvaluationRunId(null);
                    await loadTelemetry();
                    if (rep.status === "failed") {
                      setGlobalError(`Evaluation failed: ${rep.error_details || "No cases completed."}`);
                    }
                  }
                } catch (err: any) {
                  setActiveEvaluationRunId(null);
                  setGlobalError(err?.message || "Evaluation benchmark failed");
                } finally {
                  setBenchmarkLoading(false);
                }
              }}
              onCancelBenchmark={activeEvaluationRunId ? () => {
                void cancelEvaluationRun(activeEvaluationRunId).then(setBenchmarkProgress).catch((err) => setGlobalError(err?.message || "Could not cancel evaluation run."));
              } : undefined}
              onResumeBenchmark={async (runId) => {
                setGlobalError(null);
                setBenchmarkLoading(true);
                setActiveEvaluationRunId(runId);
                try {
                  const report = await resumeEvaluationRun(runId, (progress) => {
                    setBenchmarkProgress(progress);
                    if (progress.status === "queued" || progress.status === "running") setActiveEvaluationRunId(runId);
                  });
                  setBenchmarkReport(report);
                  setBenchmarkProgress(report);
                  setActiveEvaluationRunId(null);
                  await loadTelemetry();
                } catch (err: any) {
                  setGlobalError(err?.message || "Could not resume evaluation run.");
                } finally {
                  setBenchmarkLoading(false);
                }
              }}
              onCreateDataset={async (payload) => {
                if (isGuest) return;
                setGlobalError(null);
                try {
                  await createEvalDataset(payload);
                  setDatasets(await listEvalDatasets());
                } catch (err: any) {
                  setGlobalError(err?.message || "Failed to create evaluation dataset");
                  throw err;
                }
              }}
              onDeleteDataset={async (id) => {
                if (isGuest) return;
                setGlobalError(null);
                try {
                  await deleteEvalDataset(id);
                  setDatasets((prev) => prev.filter((d) => d.id !== id));
                } catch (err: any) {
                  setGlobalError(err?.message || "Failed to delete evaluation dataset");
                }
              }}
              onUpdateDataset={async (id, payload) => {
                if (isGuest) return;
                setGlobalError(null);
                try {
                  await updateEvalDataset(id, payload);
                  setDatasets(await listEvalDatasets());
                } catch (err: any) {
                  setGlobalError(err?.message || "Failed to update evaluation dataset");
                  throw err;
                }
              }}
              onDuplicateDataset={async (id) => {
                if (isGuest) return;
                setGlobalError(null);
                try {
                  const created = await duplicateEvalDataset(id);
                  setDatasets((prev) => [created, ...prev]);
                } catch (err: any) {
                  setGlobalError(err?.message || "Failed to duplicate evaluation dataset");
                  throw err;
                }
              }}
              benchmarkLoading={benchmarkLoading}
            />
          </div>
        )}

        {activeTab === "settings" && (
          <div className="flex-1 min-h-0 overflow-y-auto overscroll-contain">
            {isGuest || !account ? (
              <GuestSignInGate
                title="Account & Saved Preferences"
                description="You are currently browsing in ephemeral Guest Mode. Sign in or create an account to manage persistent retrieval defaults, Google Drive credentials, and account settings."
              />
            ) : (
              <SettingsView
                account={account}
                theme={theme}
                onChangeTheme={handleSelectTheme}
                onSignOut={handleSignOut}
                onChangePassword={authChangePassword}
                onUploadAvatar={handleUploadAvatar}
                onRemoveAvatar={handleRemoveAvatar}
                onConnectDrive={handleConnectDriveOAuth}
                onDisconnectDrive={handleDisconnectDrive}
                onSavePreferences={handleSavePreferences}
                onDeleteAccount={handleDeleteAccount}
              />
            )}
          </div>
        )}
      </div>

      {/* Global Search Modal (Ctrl/Cmd+K or Sidebar Search) */}
      <SearchConversationsModal
        isOpen={searchModalOpen}
        onClose={handleCloseSearchModal}
        sessions={sessions}
        activeSessionId={activeSessionId}
        searchQuery={sessionSearch}
        isSearching={isSearchingSessions}
        onSearchChange={handleSearchSessions}
        onSelectSession={handleSelectSession}
        onNewChat={handleNewSession}
      />
    </div>
  );
}
