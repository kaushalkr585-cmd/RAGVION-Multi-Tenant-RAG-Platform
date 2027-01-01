"use client";

import type { DynamicGreeting } from "@/lib/greetings";
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { usePathname, useRouter } from "next/navigation";
import { Loader2, AlertCircle, Upload, Trash2, FileText, Menu, Plus, ArrowLeft } from "@/components/icons";
import { createSmoothTextStreamer, SmoothTextStreamer } from "@/lib/smoothStream";
import {
  conversationCache,
  ConversationInitStatus,
  ConversationRefreshStatus,
  INITIAL_MESSAGE_PAGE_SIZE,
  OLDER_MESSAGE_PAGE_SIZE,
  areSessionListsEqual,
  mapConversationRow,
  mergeConversationMetadataList,
  readBootstrapSnapshot,
  writeBootstrapSnapshot,
} from "@/lib/conversationCache";
import { recordPerfMetric } from "@/lib/perfTelemetry";
import { serializeThreadHistory } from "@/lib/provenance";
import { reconcileEvaluationSnapshot, normalizeLifecycleStatus } from "@/lib/evaluationSync";
import { evaluationWatcher } from "@/lib/evaluationWatcher";
import { useTheme } from "@/components/ThemeProvider";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { normalizeHexColor, readStoredAccent } from "@/lib/accent";
import {
  normalizeKnowledgeMode,
  persistKnowledgeMode,
  readStoredKnowledgeMode,
  resolveBootstrappedKnowledgeMode,
} from "@/lib/knowledgeMode";
import {
  createPreferenceSaveQueue,
  mergeSavedPreferences,
  readStoredManualTheme,
  reconcileAccountTheme,
} from "@/lib/theme";
import {
  buildFallbackDocumentSuggestions,
  clearCachedDocumentSuggestionsForScope,
  computeDocumentCollectionFingerprint,
  isDocumentProcessingStatus,
  readCachedDocumentSuggestions,
  writeCachedDocumentSuggestions,
} from "@/lib/suggestions";
import {
  ActiveTab,
  BenchmarkRunResponse,
  ChatHistoryItem,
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
  KnowledgeMode,
  ManagedDocument,
  ObservabilityStats,
  QueryMode,
  RagvionPreferences,
  RetrievalStrategy,
  SuggestionMode,
  ThemeMode,
  TraceRecord,
  UploadTransferItem,
  UserAccountState,
  WorkspaceItem,
} from "@/lib/types";
import {
  applyIngestionProgressEvent,
  applyUploadTransferProgress,
  computeWeightedBatchProgress,
  createUploadTransferItem,
  formatDocumentTypeLabel,
  isDocumentActivelyProcessing,
  mergeDocumentStatusUpdate,
} from "@/lib/uploadProgress";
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
  enqueueEvaluationBenchmark,
  enqueueResumeEvaluationRun,
  ensureGuestSession,
  fetchAccountProfile,
  fetchDocumentSuggestions,
  fetchEvaluationHistoryStats,
  cancelEvaluationRun,
  cancelDocumentProcessing,
  pauseEvaluationRun,
  fetchGuestBenchmarkPreview,
  fetchGuestDocumentSuggestions,
  fetchGuestEvalDataset,
  fetchObservabilityStats,
  fetchRecentTraces,
  getConversationMessages,
  editConversationMessage,
  getDocumentsStatusBatch,
  getDriveOAuthUrl,
  getDrivePickerConfig,
  getDriveStatus,
  guestClearSession,
  guestDeleteDocument,
  guestStreamChatCompletion,
  guestUploadDocumentWithProgress,
  hasClientSessionHint,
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
  runGuestEvaluationBenchmark,
  saveUserPreferences,
  sendChatCompletion,
  setAuthSessionHint,
  streamChatCompletion,
  streamDocumentProgressSSE,
  streamGuestDocumentProgressSSE,
  updateConversationState,
  updateEvalDataset,
  submitResponseFeedback,
  submitGuestResponseFeedback,
  syncGoogleDrive,
  testDriveConnection,
  updateDriveFolder,
  uploadDocumentWithProgress,
  uploadUserAvatar,
  ApiError,
} from "@/lib/api";
import { openGoogleDrivePicker } from "@/lib/googlePicker";
import { Sidebar } from "@/components/layout/Sidebar";
import { SearchConversationsModal } from "@/components/layout/SearchConversationsModal";
import { UnifiedAskView } from "@/components/UnifiedAskView";
import { VaultView } from "@/components/VaultView";
import { AmbientGradient } from "@/components/AmbientGradient";
import {
  DocumentProcessingCard,
  UploadBatchSummary,
  UploadTransferCard,
} from "@/components/DocumentUploadProgressCard";
import { TelemetryView } from "@/components/TelemetryView";
import { SettingsView } from "@/components/SettingsView";
import { GuestSignInGate } from "@/components/GuestSignInGate";

const EMPTY_THREAD: ChatThreadItem[] = [];

function extractConversationIdFromPath(path: string | null): string | null {
  if (!path) return null;
  const match = /^\/c\/([^/?#]+)/.exec(path);
  if (!match?.[1]) return null;
  try {
    return decodeURIComponent(match[1]);
  } catch {
    return match[1];
  }
}

interface RagvionHomePageProps {
  initialGreeting?: DynamicGreeting | null;
  initialGreetingSessionKey: string;
  initialConversationId?: string | null;
}

type AuthInitializationState = "loading" | "authenticated" | "unauthenticated" | "error";

let bootstrapProfileRequest: Promise<UserAccountState> | null = null;

function fetchBootstrapProfileOnce(): Promise<UserAccountState> {
  if (!bootstrapProfileRequest) {
    bootstrapProfileRequest = fetchAccountProfile().finally(() => { bootstrapProfileRequest = null; });
  }
  return bootstrapProfileRequest;
}

function selectedDocumentsStorageKey(userId: string, workspaceId: string): string {
  return `ragvion:selected-documents:v1:${userId}:${workspaceId}`;
}

function restoreDocumentSelection(docs: ManagedDocument[], userId: string, workspaceId: string): ManagedDocument[] {
  let stored: string | null = null;
  try { stored = window.localStorage.getItem(selectedDocumentsStorageKey(userId, workspaceId)); } catch { return docs; }
  const available = new Set(docs.map((doc) => doc.id));
  let selected: Set<string>;
  try {
    selected = stored === null
      ? new Set(docs.filter((doc) => doc.selected && doc.status === "completed").map((doc) => doc.id))
      : new Set((JSON.parse(stored) as unknown[]).filter((id): id is string => typeof id === "string" && available.has(id)));
  } catch {
    selected = new Set(docs.filter((doc) => doc.selected && doc.status === "completed").map((doc) => doc.id));
  }
  const restored = docs.map((doc) => ({ ...doc, selected: selected.has(doc.id) }));
  try {
    window.localStorage.setItem(selectedDocumentsStorageKey(userId, workspaceId), JSON.stringify(restored.filter((doc) => doc.selected && doc.status === "completed").map((doc) => doc.id)));
  } catch { /* Keep selection in memory when storage is unavailable. */ }
  return restored;
}

function persistDocumentSelection(docs: ManagedDocument[], userId: string, workspaceId: string): void {
  try {
    window.localStorage.setItem(selectedDocumentsStorageKey(userId, workspaceId), JSON.stringify(docs.filter((doc) => doc.selected && doc.status === "completed").map((doc) => doc.id)));
  } catch { /* Keep selection in memory when storage is unavailable. */ }
}

function mapPersistedMessages(messages: any[]): ChatThreadItem[] {
  return messages.map((message: any) => ({
    id: message.id,
    role: message.role,
    content: message.content,
    createdAt: message.created_at,
    responseMeta: message.role === "assistant" ? {
      answer: message.content,
      conversation_id: message.conversation_id,
      sources: message.sources || [],
      citations: message.citations || [],
      guardrails: message.guardrails || null,
      model: "groq",
      conversation_mode: message.conversation_mode || "rag",
      source_types: message.source_types || [],
      knowledge_mode_used: message.knowledge_mode_used,
      selected_knowledge_mode:
        message.selected_knowledge_mode || message.provenance?.selected_knowledge_mode || null,
      response_type: message.response_type || message.provenance?.response_type || null,
      grounding_status: message.grounding_status || message.provenance?.grounding_status || null,
      retrieval_performed:
        message.retrieval_performed ?? message.provenance?.retrieval_performed ?? null,
      response_format: message.response_format || null,
      response_intent: message.response_intent || null,
      quality_evaluation: message.quality_evaluation || null,
      provenance: message.provenance || message.guardrails?.provenance || null,
      retrieval_count: (message.sources || []).length,
      strategy_used: message.strategy_used || "hybrid",
      query_mode_used: message.query_mode_used || "rewrite",
      sub_queries: [],
      execution_trace: message.execution_trace || [],
      suggested_follow_ups: [],
      execution_time_ms: message.latency_ms || 0,
      trace_id: message.trace_id,
    } : undefined,
  }));
}

export default function RagvionHomePage({ initialGreeting = null, initialGreetingSessionKey, initialConversationId = null }: RagvionHomePageProps) {
  const router = useRouter();
  const pathname = usePathname();
  const [routeConversationId, setRouteConversationId] = useState<string | null>(() =>
    initialConversationId ?? extractConversationIdFromPath(pathname)
  );
  const routeConversationIdRef = useRef<string | null>(routeConversationId);
  routeConversationIdRef.current = routeConversationId;
  const prevRouteConversationIdRef = useRef<string | null>(routeConversationId);
  const [bootstrapping, setBootstrapping] = useState(true);
  const [authStatus, setAuthStatus] = useState<AuthInitializationState>("loading");
  const [authError, setAuthError] = useState<string | null>(null);
  const [account, setAccount] = useState<UserAccountState | null>(null);
  const accountRef = useRef<UserAccountState | null>(null);
  accountRef.current = account;
  const { theme, setTheme, setAccentColor } = useTheme();
  const setAccentColorRef = useRef(setAccentColor);
  setAccentColorRef.current = setAccentColor;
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

  const isGuest = authStatus === "unauthenticated";
  const isAuthenticated = authStatus === "authenticated" && account?.signed_in === true;
  const isAuthenticatedRef = useRef(false);
  isAuthenticatedRef.current = isAuthenticated;

  useEffect(() => {
    if (!isGuest) return;
    let active = true;
    void ensureGuestSession()
      .then((session) => {
        if (active) {
          guestSessionRef.current = session.guestSessionId;
        }
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [isGuest]);

  // Workspaces & Documents (Document loading kept strictly separate from conversations)
  const [workspaces, setWorkspaces] = useState<WorkspaceItem[]>([]);
  const workspacesRef = useRef<WorkspaceItem[]>([]);
  workspacesRef.current = workspaces;
  const [activeWorkspaceId, setActiveWorkspaceId] = useState<string>("");
  const activeWorkspaceIdRef = useRef("");
  const [documents, setDocuments] = useState<ManagedDocument[]>([]);
  const documentsRef = useRef<ManagedDocument[]>([]);
  documentsRef.current = documents;
  const [documentsLoading, setDocumentsLoading] = useState(false);

  // Conversation-History Initialization & Background Refresh Lifecycle (Decoupled from Auth, Greeting & Docs)
  const [conversationInitStatus, setConversationInitStatus] = useState<ConversationInitStatus>("idle");
  const [conversationInitError, setConversationInitError] = useState<string | null>(null);
  const [conversationRefreshStatus, setConversationRefreshStatus] = useState<ConversationRefreshStatus>("idle");
  const [, setConversationRefreshError] = useState<string | null>(null);
  const conversationInitialized =
    authStatus !== "loading" &&
    (!isAuthenticated || conversationInitStatus === "ready" || conversationInitStatus === "error");
  const conversationListSeqRef = useRef(0);
  const documentsLoadSeqRef = useRef(0);
  const authUserIdRef = useRef("");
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
  const [authUploading, setAuthUploading] = useState(false);
  const [uploadTransfers, setUploadTransfers] = useState<UploadTransferItem[]>([]);
  const [trackedProcessingDocIds, setTrackedProcessingDocIds] = useState<string[]>([]);
  const [dismissedProcessingIds, setDismissedProcessingIds] = useState<string[]>([]);
  const [driveLiveSyncActive, setDriveLiveSyncActive] = useState(false);
  const uploadAbortMapRef = useRef<Map<string, AbortController>>(new Map());
  const uploadRetryFileMapRef = useRef<Map<string, File>>(new Map());
  const guestSseAbortRef = useRef<AbortController | null>(null);
  const pollErrorCountRef = useRef(0);
  const guestFileInputRef = useRef<HTMLInputElement>(null);

  // Hybrid Context-Aware Suggestion State (Empty -> Processing -> Ready -> Error)
  const [suggestionMode, setSuggestionMode] = useState<SuggestionMode>("empty");
  const [docSuggestions, setDocSuggestions] = useState<string[]>([]);
  const [docSuggestionItems, setDocSuggestionItems] = useState<import("@/lib/types").GroundedSuggestionItem[]>([]);
  const [suggestionError, setSuggestionError] = useState<string | null>(null);
  const [suggestionRefreshNonce, setSuggestionRefreshNonce] = useState(0);
  const forceRefreshSuggestionRef = useRef(false);
  const suggestionFetchSeqRef = useRef(0);
  const suggestionAbortRef = useRef<AbortController | null>(null);

  // Single Unified Chat / Ask State (Metadata separated from LRU message histories)
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [searchSessions, setSearchSessions] = useState<ChatSession[] | null>(null);
  const sessionsRef = useRef(sessions);
  sessionsRef.current = sessions;
  const [messagesById, setMessagesById] = useState<Record<string, ChatThreadItem[]>>({});
  const messagesByIdRef = useRef<Record<string, ChatThreadItem[]>>({});
  messagesByIdRef.current = messagesById;
  const [hasOlderById, setHasOlderById] = useState<Record<string, boolean>>({});
  const [activeSessionId, setActiveSessionId] = useState<string>(() => routeConversationId || "");
  const activeSessionIdRef = useRef<string>(activeSessionId);
  activeSessionIdRef.current = activeSessionId;
  const isGuestRef = useRef<boolean>(false);
  isGuestRef.current = authStatus === "unauthenticated";
  const getGuestSessionIdRef = useRef<() => string>(() => "");
  getGuestSessionIdRef.current = getGuestSessionId;
  const handleUploadFilesRef = useRef<(files: FileList | File[]) => Promise<void>>(async () => {});
  const [conversationLoadingId, setConversationLoadingId] = useState<string | null>(routeConversationId);
  const [loadingOlderMessages, setLoadingOlderMessages] = useState(false);
  const conversationRouteLoadRef = useRef(0);
  const activeRouteFetchConvRef = useRef<string | null>(null);
  const loadedConversationIdsRef = useRef(new Set<string>());
  const [greetingSessionKey, setGreetingSessionKey] = useState(initialGreetingSessionKey);
  const [sessionSearch, setSessionSearch] = useState<string>("");
  const [isSearchingSessions, setIsSearchingSessions] = useState(false);
  const searchDebounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const searchSeqRef = useRef<number>(0);
  const [query, setQuery] = useState("");
  const [selectedContext, setSelectedContext] = useState("");
  const [strategy, setStrategy] = useState<RetrievalStrategy>("hybrid_rerank");
  const [queryMode, setQueryMode] = useState<QueryMode>("rewrite");
  const [knowledgeMode, setKnowledgeMode] = useState<KnowledgeMode>("hybrid_knowledge");
  const knowledgeModeRef = useRef<KnowledgeMode>("hybrid_knowledge");
  const knowledgeModeChangeSeqRef = useRef<number>(0);
  const knowledgeModeSavedSeqRef = useRef<number>(0);
  const [topK, setTopK] = useState(4);
  const [isLoading, setIsLoading] = useState(false);
  const [streamingMessageId, setStreamingMessageId] = useState<string | null>(null);
  const [streamingText, setStreamingText] = useState<string>("");
  const streamingTextRef = useRef<string>("");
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
  const [pausingBenchmark, setPausingBenchmark] = useState(false);
  const [cancellingBenchmark, setCancellingBenchmark] = useState(false);
  const pauseInFlightRef = useRef(false);
  const cancelInFlightRef = useRef(false);
  const resumeInFlightRef = useRef(false);
  const evalTabLoadedRef = useRef<boolean>(false);
  const autoBenchStartedRef = useRef<boolean>(false);

  const selectedFiles = useMemo(
    () => documents.filter((d) => d.selected && d.status === "completed"),
    [documents]
  );
  const selectedFilesRef = useRef<ManagedDocument[]>(selectedFiles);
  selectedFilesRef.current = selectedFiles;

  const hasProcessingDocuments = useMemo(
    () =>
      guestUploading ||
      authUploading ||
      documents.some((d) => isDocumentProcessingStatus(d.status)),
    [guestUploading, authUploading, documents]
  );

  const firstGuestWorkspaceId = isGuest ? (documents[0]?.workspaceId ?? "") : "";
  const suggestionScopeKey = useMemo(() => {
    if (isAuthenticated && account?.user_id && activeWorkspaceId) {
      return `auth:${account.user_id}:${activeWorkspaceId}`;
    }
    if (isGuest) {
      const gid = firstGuestWorkspaceId || guestSessionRef.current;
      return gid ? `guest:${gid}` : "";
    }
    return "";
  }, [isAuthenticated, isGuest, account?.user_id, activeWorkspaceId, firstGuestWorkspaceId]);
  const suggestionScopeKeyRef = useRef<string>(suggestionScopeKey);
  suggestionScopeKeyRef.current = suggestionScopeKey;

  const activeDocFingerprint = useMemo(
    () => computeDocumentCollectionFingerprint(selectedFiles, 4),
    [selectedFiles]
  );

  const handleRetryDocumentSuggestions = useCallback(() => {
    if (suggestionScopeKeyRef.current) {
      clearCachedDocumentSuggestionsForScope(suggestionScopeKeyRef.current);
    }
    forceRefreshSuggestionRef.current = true;
    setSuggestionRefreshNonce((prev) => prev + 1);
  }, []);

  useEffect(() => {
    suggestionAbortRef.current?.abort();
    suggestionAbortRef.current = null;

    if (hasProcessingDocuments) {
      setSuggestionMode("processing");
      setDocSuggestions([]);
      setDocSuggestionItems([]);
      setSuggestionError(null);
      return;
    }

    const activeDocs = selectedFilesRef.current;
    if (activeDocs.length === 0) {
      setSuggestionMode("empty");
      setDocSuggestions([]);
      setDocSuggestionItems([]);
      setSuggestionError(null);
      return;
    }

    const scopeSnapshot =
      suggestionScopeKey ||
      (isGuestRef.current && guestSessionRef.current ? `guest:${guestSessionRef.current}` : "");
    if (!scopeSnapshot) {
      return;
    }

    const forceRefresh = forceRefreshSuggestionRef.current;
    forceRefreshSuggestionRef.current = false;

    if (!forceRefresh) {
      const cached = readCachedDocumentSuggestions(scopeSnapshot, activeDocFingerprint);
      if (cached && cached.suggestions.length > 0) {
        setDocSuggestions(cached.suggestions);
        setDocSuggestionItems(cached.grounded_suggestions || []);
        setSuggestionMode("ready");
        setSuggestionError(null);
        return;
      }
    }

    const reqSeq = ++suggestionFetchSeqRef.current;
    const controller = new AbortController();
    suggestionAbortRef.current = controller;
    const docIdsSnapshot = activeDocs.map((d) => d.id);
    const docsSnapshot = activeDocs;
    const workspaceSnapshot = activeWorkspaceIdRef.current;
    const guestIdSnapshot = guestSessionRef.current;
    const fingerprintSnapshot = activeDocFingerprint;
    const guestFlow = isGuestRef.current;

    setSuggestionMode("processing");
    setSuggestionError(null);

    void (async () => {
      try {
        const res = guestFlow
          ? await fetchGuestDocumentSuggestions(
              {
                guestSessionId: guestIdSnapshot,
                documentIds: docIdsSnapshot,
                count: 4,
                forceRefresh,
              },
              { signal: controller.signal }
            )
          : await fetchDocumentSuggestions(
              {
                workspaceId: workspaceSnapshot || undefined,
                documentIds: docIdsSnapshot,
                count: 4,
                forceRefresh,
              },
              { signal: controller.signal }
            );

        if (controller.signal.aborted || reqSeq !== suggestionFetchSeqRef.current) {
          return;
        }

        if (res.state === "ready" && res.suggestions.length > 0) {
          writeCachedDocumentSuggestions(scopeSnapshot, fingerprintSnapshot, res);
          setDocSuggestions(res.suggestions);
          setDocSuggestionItems(res.grounded_suggestions || []);
          setSuggestionMode("ready");
          setSuggestionError(null);
        } else if (res.state === "empty" && docsSnapshot.length === 0) {
          setDocSuggestions([]);
          setDocSuggestionItems([]);
          setSuggestionMode("empty");
          setSuggestionError(null);
        } else {
          setDocSuggestions(
            res.suggestions.length > 0
              ? res.suggestions
              : buildFallbackDocumentSuggestions(docsSnapshot)
          );
          setDocSuggestionItems(res.grounded_suggestions || []);
          setSuggestionMode("error");
          setSuggestionError(res.error || "Unable to generate tailored document questions.");
        }
      } catch (err) {
        if (
          controller.signal.aborted ||
          (err instanceof DOMException && err.name === "AbortError") ||
          reqSeq !== suggestionFetchSeqRef.current
        ) {
          return;
        }
        setDocSuggestions(buildFallbackDocumentSuggestions(docsSnapshot));
        setDocSuggestionItems([]);
        setSuggestionMode("error");
        setSuggestionError(
          err instanceof Error ? err.message : "Unable to generate document suggestions."
        );
      }
    })();

    return () => {
      controller.abort();
    };
  }, [
    isAuthenticated,
    isGuest,
    hasProcessingDocuments,
    suggestionScopeKey,
    activeDocFingerprint,
    suggestionRefreshNonce,
  ]);
  const activeSessionMetadata = sessions.find((s) => s.id === activeSessionId);
  const activeMessages = activeSessionId ? (messagesById[activeSessionId] ?? EMPTY_THREAD) : EMPTY_THREAD;
  const activeSession: ChatSession = useMemo(
    () => ({
      ...(activeSessionMetadata || {
        id: activeSessionId || "draft",
        title: "New Conversation",
        updatedAt: "",
      }),
      messages: activeMessages,
    }),
    [activeSessionMetadata, activeSessionId, activeMessages]
  );

  const sessionEvaluationsMemo = useMemo(
    () =>
      sessions.flatMap((s) => {
        const threadMsgs = messagesById[s.id] || EMPTY_THREAD;
        return threadMsgs.flatMap((m, idx) => {
          if (m.role !== "assistant" || !m.responseMeta) return [];
          const prevUser = threadMsgs[idx - 1];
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
        });
      }),
    [sessions, messagesById]
  );

  const handleOpenDocumentsTab = useCallback(() => setActiveTab("documents"), []);
  const handleOpenGoogleDriveTab = useCallback(() => {
    setActiveTab("documents");
    window.setTimeout(() => {
      document.getElementById("google-drive-connector")?.scrollIntoView({ behavior: "smooth", block: "center" });
    }, 120);
  }, []);
  const handleOpenGitHubTab = useCallback(() => {
    setActiveTab("documents");
    window.setTimeout(() => {
      document.getElementById("github-connector")?.scrollIntoView({ behavior: "smooth", block: "center" });
    }, 120);
  }, []);
  const handleOpenNotionTab = useCallback(() => {
    setActiveTab("documents");
    window.setTimeout(() => {
      document.getElementById("notion-connector")?.scrollIntoView({ behavior: "smooth", block: "center" });
    }, 120);
  }, []);
  const handleOpenWebCrawlerTab = useCallback(() => {
    setActiveTab("documents");
    window.setTimeout(() => {
      document.getElementById("web-crawler")?.scrollIntoView({ behavior: "smooth", block: "center" });
    }, 120);
  }, []);
  const handleClearSelectedContextMemo = useCallback(() => setSelectedContext(""), []);
  const handleStopGenerationMemo = useCallback(() => abortControllerRef.current?.abort(), []);
  const handleUploadLocalFilesMemo = useCallback(
    (fl: FileList | File[]) => handleUploadFilesRef.current(fl),
    []
  );

  const navigateConversationRoute = useCallback(
    (convId: string | null, options?: { replace?: boolean }) => {
      const normalized = convId || null;
      setRouteConversationId(normalized);
      routeConversationIdRef.current = normalized;
      if (typeof window === "undefined") return;
      const targetPath = normalized ? `/c/${encodeURIComponent(normalized)}` : "/";
      const currentFull = `${window.location.pathname}${window.location.search}`;
      if (currentFull !== targetPath) {
        if (options?.replace) {
          window.history.replaceState(null, "", targetPath);
        } else {
          window.history.pushState(null, "", targetPath);
        }
      }
    },
    []
  );

  const updateThreadMessages = useCallback(
    (
      convId: string,
      updater: (prev: ChatThreadItem[]) => ChatThreadItem[],
      options?: { hasMoreOlder?: boolean; knownMessageCount?: number; details?: any | null }
    ) => {
      const scopeUser = authUserIdRef.current || "guest";
      const base =
        messagesByIdRef.current[convId] ||
        conversationCache.getThread(scopeUser, convId)?.messages ||
        EMPTY_THREAD;
      const next = updater(base);
      messagesByIdRef.current = { ...messagesByIdRef.current, [convId]: next };
      conversationCache.updateMessages(scopeUser, convId, () => next, options);
      setMessagesById((prev) => ({ ...prev, [convId]: next }));
      if (options?.hasMoreOlder !== undefined) {
        setHasOlderById((prev) => ({ ...prev, [convId]: options.hasMoreOlder! }));
      }
    },
    []
  );

  const handleFeedbackMemo = useCallback(
    async ({
      messageId,
      responseId,
      score,
      question,
      answer,
      reason,
      comment,
    }: {
      messageId: string;
      responseId: string;
      score: number;
      question: string;
      answer: string;
      reason?: string;
      comment?: string;
    }) => {
      if (!responseId) {
        throw new Error("The response reference is missing. Please refresh this chat and try again.");
      }
      const targetId = activeSessionIdRef.current;
      const previousScore = (messagesByIdRef.current[targetId] || EMPTY_THREAD).find(
        (message) => message.id === messageId
      )?.feedbackScore;
      updateThreadMessages(targetId, (current) =>
        current.map((m) => (m.id === messageId ? { ...m, feedbackScore: score } : m))
      );
      try {
        if (isGuestRef.current) {
          await submitGuestResponseFeedback({
            guestSessionId: getGuestSessionIdRef.current(),
            responseId,
            question,
            answer,
            score,
            reason,
            comment,
          });
        } else {
          await submitResponseFeedback({ responseId, score, reason, comment });
        }
      } catch (error) {
        updateThreadMessages(targetId, (current) =>
          current.map((m) => (m.id === messageId ? { ...m, feedbackScore: previousScore } : m))
        );
        throw error;
      }
    },
    [updateThreadMessages]
  );

  const getSavedScrollState = useCallback((conversationId: string) => {
    const scopeUser = authUserIdRef.current || "guest";
    return conversationCache.getScrollState(scopeUser, conversationId);
  }, []);

  const handleSaveScrollState = useCallback(
    (conversationId: string, scrollTop: number | null, isAtBottom: boolean) => {
      const scopeUser = authUserIdRef.current || "guest";
      conversationCache.setScrollState(scopeUser, conversationId, { scrollTop, isAtBottom });
    },
    []
  );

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

  const preferencesSaveQueueRef = useRef<ReturnType<
    typeof createPreferenceSaveQueue<RagvionPreferences, UserAccountState>
  > | null>(null);

  const getPreferencesSaveQueue = useCallback(() => {
    if (!preferencesSaveQueueRef.current) {
      preferencesSaveQueueRef.current = createPreferenceSaveQueue<
        RagvionPreferences,
        UserAccountState
      >(
        (prefs) => saveUserPreferences(prefs),
        (updated) => {
          const { account: reconciledUpdated } = reconcileAccountTheme(updated);
          const hasUnflushedLocalModeChange =
            knowledgeModeChangeSeqRef.current > knowledgeModeSavedSeqRef.current;
          const resolvedMode = hasUnflushedLocalModeChange
            ? knowledgeModeRef.current
            : normalizeKnowledgeMode(
                reconciledUpdated.preferences.knowledge_mode,
                knowledgeModeRef.current
              );
          const mergedUpdated: UserAccountState =
            reconciledUpdated.preferences.knowledge_mode === resolvedMode
              ? reconciledUpdated
              : {
                  ...reconciledUpdated,
                  preferences: {
                    ...reconciledUpdated.preferences,
                    knowledge_mode: resolvedMode,
                  },
                };
          accountRef.current = mergedUpdated;
          setAccount(mergedUpdated);
          setStrategy(mergedUpdated.preferences.default_retrieval_strategy);
          setQueryMode(mergedUpdated.preferences.default_query_mode);
          if (!hasUnflushedLocalModeChange && mergedUpdated.preferences.knowledge_mode) {
            knowledgeModeRef.current = resolvedMode;
            setKnowledgeMode(resolvedMode);
            persistKnowledgeMode(resolvedMode);
          }
          setTopK(mergedUpdated.preferences.default_top_k);
        }
      );
    }
    return preferencesSaveQueueRef.current;
  }, []);

  const enqueuePreferencesSave = useCallback(
    async (
      newPrefs: RagvionPreferences,
      options?: { allowThemeUpdate?: boolean; authenticatedOverride?: boolean }
    ) => {
      const canSave = options?.authenticatedOverride ?? isAuthenticatedRef.current;
      if (!canSave) return;
      const safePrefs = mergeSavedPreferences(
        {
          ...newPrefs,
          knowledge_mode: normalizeKnowledgeMode(
            newPrefs.knowledge_mode ?? knowledgeModeRef.current
          ),
        },
        {
          explicitThemeUpdate: options?.allowThemeUpdate,
        }
      );
      const sentSeq = knowledgeModeChangeSeqRef.current;
      await getPreferencesSaveQueue().enqueue(safePrefs);
      if (sentSeq > knowledgeModeSavedSeqRef.current) {
        knowledgeModeSavedSeqRef.current = sentSeq;
      }
    },
    [getPreferencesSaveQueue]
  );

  const commitSessions = useCallback(
    (
      updater: ChatSession[] | ((prev: ChatSession[]) => ChatSession[]),
      options?: { workspaceId?: string; userId?: string; persistSnapshot?: boolean }
    ) => {
      setSessions((prev) => {
        const next = typeof updater === "function" ? updater(prev) : updater;
        const resolved = areSessionListsEqual(prev, next) ? prev : next;
        const uid = options?.userId ?? authUserIdRef.current;
        const wsId = options?.workspaceId ?? activeWorkspaceIdRef.current;
        if (uid && wsId) {
          conversationCache.setConversationList(uid, wsId, resolved);
          if (options?.persistSnapshot !== false) {
            writeBootstrapSnapshot({
              userId: uid,
              workspaceId: wsId,
              workspaces: workspacesRef.current,
              sessions: resolved,
              cachedAt: Date.now(),
            });
          }
        }
        return resolved;
      });
    },
    []
  );

  // Refs for auth bootstrap so theme/preference callback updates NEVER re-trigger app bootstrap
  const setThemeRef = useRef(setTheme);
  setThemeRef.current = setTheme;
  const enqueuePreferencesSaveRef = useRef(enqueuePreferencesSave);
  enqueuePreferencesSaveRef.current = enqueuePreferencesSave;

  const clearExpiredAccountState = useCallback(() => {
    conversationListSeqRef.current += 1;
    documentsLoadSeqRef.current += 1;
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    uploadAbortMapRef.current.forEach((ctrl) => ctrl.abort());
    uploadAbortMapRef.current.clear();
    uploadRetryFileMapRef.current.clear();
    guestSseAbortRef.current?.abort();
    guestSseAbortRef.current = null;
    setUploadTransfers([]);
    setDriveLiveSyncActive(false);
    getPreferencesSaveQueue().reset();
    conversationCache.clearAll();
    setAuthSessionHint(false);
    writeBootstrapSnapshot(null);
    if (typeof window !== "undefined") {
      try {
        Object.keys(window.localStorage).forEach((key) => {
          if (key.startsWith("ragvion:selected-documents:v1:") || key === "ragvion-knowledge-mode") {
            window.localStorage.removeItem(key);
          }
        });
        window.sessionStorage.removeItem("suggestionCache");
      } catch {
        // Ignore storage errors in restricted browser contexts
      }
    }
    authUserIdRef.current = "";
    activeWorkspaceIdRef.current = "";
    setAccount(null);
    setAuthStatus("unauthenticated");
    setAuthError(null);
    setWorkspaces([]);
    setActiveWorkspaceId("");
    setDocuments([]);
    setDocumentsLoading(false);
    setDriveStatus(null);
    setDriveFiles([]);
    setDriveBreadcrumbs([{ id: "root", name: "My Drive" }]);
    setDriveNextPageToken(null);
    setDriveFolderId("root");
    setDriveSearchQuery("");
    setDriveTestReport(null);
    setDriveLoading(false);
    setStats(null);
    setTraces([]);
    setDatasets([]);
    setGoldenSamples([]);
    setSessions([]);
    setSearchSessions(null);
    setMessagesById({});
    messagesByIdRef.current = {};
    setHasOlderById({});
    loadedConversationIdsRef.current.clear();
    setConversationInitStatus("idle");
    setConversationInitError(null);
    setConversationRefreshStatus("idle");
    setConversationRefreshError(null);
    setActiveSessionId("");
    evaluationWatcher.stopLocalWatch(true);
    setRuns([]);
    setBenchmarkProgress(null);
    setBenchmarkReport(null);
    setActiveEvaluationRunId(null);
    setPausingBenchmark(false);
    setCancellingBenchmark(false);
    setBenchmarkLoading(false);
  }, [getPreferencesSaveQueue]);

  // Independent Lifecycle 2A: Documents synchronization (never resets conversation init or auth)
  const syncWorkspaceDocuments = useCallback(
    async (
      wsId: string,
      userId: string = authUserIdRef.current,
      options?: { keepExistingUntilLoaded?: boolean }
    ) => {
      if (!wsId || !userId) return;
      const docReqId = ++documentsLoadSeqRef.current;
      const isCurrentDocReq = () =>
        docReqId === documentsLoadSeqRef.current &&
        userId === authUserIdRef.current &&
        wsId === activeWorkspaceIdRef.current;

      if (!options?.keepExistingUntilLoaded) {
        setDocuments([]);
        setDocumentsLoading(true);
      }

      try {
        const docs = await listDocuments(wsId);
        if (isCurrentDocReq()) {
          setDocuments(restoreDocumentSelection(docs, userId, wsId));
        }
      } catch (error) {
        if (!isCurrentDocReq()) return;
        if (error instanceof ApiError && error.status === 401) clearExpiredAccountState();
        else setGlobalError(error instanceof Error ? error.message : "Couldn’t load workspace documents.");
      } finally {
        if (isCurrentDocReq()) setDocumentsLoading(false);
      }
    },
    [clearExpiredAccountState]
  );

  // Independent Lifecycle 2B & 3: Conversation Initialization vs Background Refresh
  const syncWorkspaceConversations = useCallback(
    async (
      wsId: string,
      userId: string = authUserIdRef.current,
      options: { mode: "init" | "background" }
    ) => {
      if (!wsId || !userId) return;
      const listReqId = ++conversationListSeqRef.current;
      const isCurrentListReq = () =>
        listReqId === conversationListSeqRef.current &&
        userId === authUserIdRef.current &&
        wsId === activeWorkspaceIdRef.current;

      const hasVisibleWorkspaceSessions =
        sessionsRef.current.length > 0 &&
        sessionsRef.current.every((s) => !s.workspaceId || s.workspaceId === wsId);
      const effectiveMode =
        options.mode === "init" && !hasVisibleWorkspaceSessions ? "init" : "background";

      if (effectiveMode === "init") {
        setConversationInitStatus("initializing");
        setConversationInitError(null);
      } else {
        setConversationRefreshStatus("refreshing");
        setConversationRefreshError(null);
      }

      const recentPromise = conversationCache
        .loadConversationPartition({ userId, workspaceId: wsId, archived: false })
        .then((recentRows) => {
          if (!isCurrentListReq()) return;
          setSessions((prev) => {
            const base = prev.every((s) => !s.workspaceId || s.workspaceId === wsId) ? prev : [];
            const next = mergeConversationMetadataList(base, recentRows, "recent");
            const resolved = areSessionListsEqual(prev, next) ? prev : next;
            conversationCache.setConversationList(userId, wsId, resolved, {
              recentLoaded: true,
              updateTimestamp: true,
            });
            writeBootstrapSnapshot({
              userId,
              workspaceId: wsId,
              workspaces: workspacesRef.current,
              sessions: resolved,
              cachedAt: Date.now(),
            });
            return resolved;
          });
          setConversationInitStatus("ready");
          setConversationInitError(null);
          setConversationRefreshStatus("idle");
          setConversationRefreshError(null);
        })
        .catch((error) => {
          if (!isCurrentListReq()) return;
          if (error instanceof ApiError && error.status === 401) {
            clearExpiredAccountState();
            return;
          }
          const msg = error instanceof Error ? error.message : "Couldn’t load recent conversations.";
          if (effectiveMode === "init" && sessionsRef.current.length === 0) {
            setConversationInitStatus("error");
            setConversationInitError(msg);
          } else {
            // Preserve populated sidebar conversations on background refresh errors
            setConversationInitStatus("ready");
            setConversationRefreshStatus("error");
            setConversationRefreshError(msg);
          }
        });

      const archivedPromise = conversationCache
        .loadConversationPartition({ userId, workspaceId: wsId, archived: true })
        .then((archivedRows) => {
          if (!isCurrentListReq()) return;
          setSessions((prev) => {
            const base = prev.every((s) => !s.workspaceId || s.workspaceId === wsId) ? prev : [];
            const next = mergeConversationMetadataList(base, archivedRows, "archived");
            const resolved = areSessionListsEqual(prev, next) ? prev : next;
            conversationCache.setConversationList(userId, wsId, resolved, {
              archivedLoaded: true,
            });
            writeBootstrapSnapshot({
              userId,
              workspaceId: wsId,
              workspaces: workspacesRef.current,
              sessions: resolved,
              cachedAt: Date.now(),
            });
            return resolved;
          });
        })
        .catch((error) => {
          if (!isCurrentListReq()) return;
          if (error instanceof ApiError && error.status === 401) {
            clearExpiredAccountState();
          }
        });

      await Promise.all([recentPromise, archivedPromise]);
    },
    [clearExpiredAccountState]
  );

  // Lifecycle Helper: Apply authenticated profile & preferences cleanly
  const applyResolvedProfile = useCallback(
    (profile: UserAccountState) => {
      const {
        account: reconciledProfile,
        activeThemeOverride,
        shouldSyncBackendTheme,
      } = reconcileAccountTheme(profile);
      setAccount(reconciledProfile);
      accountRef.current = reconciledProfile;
      authUserIdRef.current = reconciledProfile.user_id;
      setAuthSessionHint(reconciledProfile.signed_in === true);
      setAuthStatus(reconciledProfile.signed_in ? "authenticated" : "unauthenticated");
      setAuthError(null);
      if (activeThemeOverride && readStoredManualTheme() !== activeThemeOverride) {
        setThemeRef.current(activeThemeOverride);
      }
      if (reconciledProfile.signed_in) {
        const remoteAccent = normalizeHexColor(reconciledProfile.preferences.accent_color);
        if (remoteAccent && remoteAccent !== readStoredAccent()) {
          setAccentColorRef.current(remoteAccent);
        }
      }
      if (shouldSyncBackendTheme) {
        void enqueuePreferencesSaveRef
          .current(
            {
              ...reconciledProfile.preferences,
              theme: shouldSyncBackendTheme,
            },
            { allowThemeUpdate: true, authenticatedOverride: true }
          )
          .catch(() => {});
      }
      setStrategy(reconciledProfile.preferences.default_retrieval_strategy);
      setQueryMode(reconciledProfile.preferences.default_query_mode);
      const resolvedProfileMode = resolveBootstrappedKnowledgeMode({
        profileMode: reconciledProfile.preferences.knowledge_mode,
        storedMode: readStoredKnowledgeMode(),
        currentMode: knowledgeModeRef.current,
        hasLocalUserOverride: knowledgeModeChangeSeqRef.current > 0,
        isSignedIn: reconciledProfile.signed_in,
      });
      knowledgeModeRef.current = resolvedProfileMode;
      setKnowledgeMode(resolvedProfileMode);
      persistKnowledgeMode(resolvedProfileMode);
      if (
        reconciledProfile.signed_in &&
        reconciledProfile.preferences.knowledge_mode !== resolvedProfileMode
      ) {
        const syncedProfileAccount: UserAccountState = {
          ...reconciledProfile,
          preferences: {
            ...reconciledProfile.preferences,
            knowledge_mode: resolvedProfileMode,
          },
        };
        accountRef.current = syncedProfileAccount;
        setAccount(syncedProfileAccount);
        void enqueuePreferencesSaveRef
          .current(
            {
              ...reconciledProfile.preferences,
              theme: shouldSyncBackendTheme || reconciledProfile.preferences.theme,
              knowledge_mode: resolvedProfileMode,
            },
            {
              allowThemeUpdate: Boolean(shouldSyncBackendTheme),
              authenticatedOverride: true,
            }
          )
          .catch(() => {});
      }
      setTopK(reconciledProfile.preferences.default_top_k);
      setDriveFolderId(reconciledProfile.google_drive.folder_id || "root");
      return reconciledProfile;
    },
    []
  );

  const setLoadedDocuments = (docs: ManagedDocument[], workspaceId = activeWorkspaceIdRef.current) => {
    if (workspaceId !== activeWorkspaceIdRef.current) return;
    const userId = authUserIdRef.current;
    setDocuments(userId && workspaceId ? restoreDocumentSelection(docs, userId, workspaceId) : docs);
  };

  const toggleDocumentSelection = (id: string) => {
    setDocuments((current) => {
      const next = current.map((doc) => doc.id === id ? { ...doc, selected: !doc.selected } : doc);
      if (authUserIdRef.current && activeWorkspaceIdRef.current) persistDocumentSelection(next, authUserIdRef.current, activeWorkspaceIdRef.current);
      return next;
    });
  };

  // Independent Lifecycle 1: Authentication Initialization (runs once on mount; never re-triggered by theme/route/tabs)
  useEffect(() => {
    let mounted = true;

    const storedMode = readStoredKnowledgeMode();
    if (storedMode && knowledgeModeChangeSeqRef.current === 0) {
      knowledgeModeRef.current = storedMode;
      setKnowledgeMode(storedMode);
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

    async function bootstrapAuth() {
      const bootStarted = typeof performance !== "undefined" ? performance.now() : 0;
      const snapshot = hasClientSessionHint() ? readBootstrapSnapshot() : null;
      if (snapshot && mounted) {
        if (snapshot.workspaces.length > 0) {
          setWorkspaces(snapshot.workspaces);
          workspacesRef.current = snapshot.workspaces;
        }
        if (snapshot.workspaceId) {
          activeWorkspaceIdRef.current = snapshot.workspaceId;
          setActiveWorkspaceId(snapshot.workspaceId);
        }
        if (snapshot.sessions.length > 0) {
          setSessions(snapshot.sessions);
          setConversationInitStatus("ready");
          if (snapshot.workspaceId) {
            conversationCache.setConversationList(snapshot.userId, snapshot.workspaceId, snapshot.sessions, {
              recentLoaded: true,
              fetchedAt: 0,
            });
          }
        }
      }

      void checkBackendHealth()
        .then((healthy) => {
          if (mounted) setBackendOnline(healthy);
        })
        .catch(() => {
          if (mounted) setBackendOnline(false);
        });

      try {
        const profile = await fetchBootstrapProfileOnce();
        if (!mounted) return;

        applyResolvedProfile(profile);
        setBootstrapping(false);

        if (typeof performance !== "undefined") {
          recordPerfMetric("app_init", performance.now() - bootStarted, {
            signed_in: profile.signed_in,
            had_snapshot: Boolean(snapshot && snapshot.userId === profile.user_id),
          });
        }

        if (profile.signed_in) {
          if (snapshot && snapshot.userId !== profile.user_id) {
            conversationCache.clearUser(snapshot.userId);
            writeBootstrapSnapshot(null);
            setSessions([]);
            setWorkspaces([]);
            workspacesRef.current = [];
            activeWorkspaceIdRef.current = "";
            setActiveWorkspaceId("");
            setConversationInitStatus("idle");
          }

          void getDriveStatus()
            .then((dStatus) => {
              if (!mounted || authUserIdRef.current !== profile.user_id || !dStatus) return;
              setDriveStatus(dStatus);
              setDriveFolderId(dStatus.default_folder_id || "root");
            })
            .catch(() => {});

          const wsList = await listWorkspaces();
          if (!mounted || authUserIdRef.current !== profile.user_id) return;
          setWorkspaces(wsList);
          workspacesRef.current = wsList;

          const warmWsStillValid =
            activeWorkspaceIdRef.current &&
            wsList.some((w) => w.id === activeWorkspaceIdRef.current);
          const resolvedWs = warmWsStillValid
            ? activeWorkspaceIdRef.current
            : (wsList[0]?.id || "");
          activeWorkspaceIdRef.current = resolvedWs;
          setActiveWorkspaceId(resolvedWs);
        } else {
          writeBootstrapSnapshot(null);
          setWorkspaces([]);
          workspacesRef.current = [];
          activeWorkspaceIdRef.current = "";
          setActiveWorkspaceId("");
          setSessions([]);
          setConversationInitStatus("idle");
          setConversationInitError(null);
        }
      } catch (error) {
        if (!mounted) return;
        const isUnauthorized = error instanceof ApiError && error.status === 401;
        if (isUnauthorized) {
          setAuthSessionHint(false);
          writeBootstrapSnapshot(null);
          conversationCache.clearAll();
          setSessions([]);
          setWorkspaces([]);
          workspacesRef.current = [];
          activeWorkspaceIdRef.current = "";
          setActiveWorkspaceId("");
          authUserIdRef.current = "";
          setAccount(null);
          setAuthStatus("unauthenticated");
          setAuthError(null);
          setConversationInitStatus("idle");
        } else {
          authUserIdRef.current = "";
          setAccount(null);
          setAuthStatus("error");
          setAuthError(error instanceof Error ? error.message : "Couldn’t restore your session.");
        }
        setBootstrapping(false);
      }
    }

    bootstrapAuth();
    return () => {
      mounted = false;
    };
  }, [applyResolvedProfile]);

  // Independent Lifecycle 2: Workspace Conversations & Documents Init / Cache Restore
  useEffect(() => {
    if (authStatus !== "authenticated") return;
    const userId = account?.user_id || authUserIdRef.current;
    const wsId = activeWorkspaceId;
    if (!userId || !wsId) return;

    const cachedList = conversationCache.getConversationList(userId, wsId);
    if (cachedList && cachedList.sessions.length > 0) {
      commitSessions(cachedList.sessions, { workspaceId: wsId, userId, persistSnapshot: false });
      setConversationInitStatus("ready");
      setConversationInitError(null);
      if (!conversationCache.isListFresh(cachedList)) {
        void syncWorkspaceConversations(wsId, userId, { mode: "background" });
      }
    } else if (
      sessionsRef.current.length > 0 &&
      sessionsRef.current.every((s) => !s.workspaceId || s.workspaceId === wsId)
    ) {
      setConversationInitStatus("ready");
      setConversationInitError(null);
      void syncWorkspaceConversations(wsId, userId, { mode: "background" });
    } else {
      if (sessionsRef.current.length > 0) {
        setSessions([]);
      }
      void syncWorkspaceConversations(wsId, userId, { mode: "init" });
    }

    void syncWorkspaceDocuments(wsId, userId, {
      keepExistingUntilLoaded: documentsRef.current.some((d) => d.workspaceId === wsId),
    });

    void listEvalRuns(wsId)
      .then((wsRuns) => {
        if (userId === authUserIdRef.current && wsId === activeWorkspaceIdRef.current) {
          setRuns(wsRuns);
        }
      })
      .catch(() => {});
  }, [
    authStatus,
    account?.user_id,
    activeWorkspaceId,
    commitSessions,
    syncWorkspaceConversations,
    syncWorkspaceDocuments,
  ]);

  // Independent Lifecycle 3: Stale-only Background Refresh on tab return (delegated to store, zero skeletons)
  useEffect(() => {
    if (authStatus !== "authenticated" || !activeWorkspaceId) return;
    const userId = account?.user_id || authUserIdRef.current;
    if (!userId) return;

    return conversationCache.subscribeStaleRefresh({
      userId,
      workspaceId: activeWorkspaceId,
      onStale: () => {
        if (userId === authUserIdRef.current && activeWorkspaceId === activeWorkspaceIdRef.current) {
          void syncWorkspaceConversations(activeWorkspaceId, userId, { mode: "background" });
        }
      },
    });
  }, [authStatus, account?.user_id, activeWorkspaceId, syncWorkspaceConversations]);

  const retryAuthInitialization = async () => {
    conversationListSeqRef.current += 1;
    documentsLoadSeqRef.current += 1;
    getPreferencesSaveQueue().reset();
    authUserIdRef.current = "";
    activeWorkspaceIdRef.current = "";
    setAccount(null);
    setAuthStatus("loading");
    setAuthError(null);
    setBootstrapping(true);
    try {
      const profile = await fetchAccountProfile();
      applyResolvedProfile(profile);
      setBootstrapping(false);
      if (!profile.signed_in) {
        conversationCache.clearAll();
        writeBootstrapSnapshot(null);
        setWorkspaces([]);
        workspacesRef.current = [];
        setActiveWorkspaceId("");
        setDocuments([]);
        setSessions([]);
        setConversationInitStatus("idle");
        return;
      }
      void getDriveStatus()
        .then((status) => {
          if (authUserIdRef.current === profile.user_id && status) setDriveStatus(status);
        })
        .catch(() => {});
      const wsList = await listWorkspaces();
      if (authUserIdRef.current !== profile.user_id) return;
      setWorkspaces(wsList);
      workspacesRef.current = wsList;
      const firstWs = wsList[0]?.id || "";
      activeWorkspaceIdRef.current = firstWs;
      setActiveWorkspaceId(firstWs);
    } catch (error) {
      setAccount(null);
      authUserIdRef.current = "";
      activeWorkspaceIdRef.current = "";
      const isUnauthorized = error instanceof ApiError && error.status === 401;
      if (isUnauthorized) {
        setAuthSessionHint(false);
        writeBootstrapSnapshot(null);
        conversationCache.clearAll();
        setSessions([]);
      }
      setAuthStatus(isUnauthorized ? "unauthenticated" : "error");
      setAuthError(
        isUnauthorized
          ? null
          : error instanceof Error
            ? error.message
            : "Couldn’t restore your session."
      );
      setBootstrapping(false);
    }
  };

  // Batch-poll processing documents with adaptive backoff; stops automatically on terminal states
  const activePollingDocKey = useMemo(
    () =>
      documents
        .filter((d) => isDocumentActivelyProcessing(d.status))
        .map((d) => d.id)
        .sort()
        .join(","),
    [documents]
  );

  // Real-time SSE progress stream for authenticated uploads & Google Drive imports
  useEffect(() => {
    if (!isAuthenticated || (!activePollingDocKey && !driveLiveSyncActive)) {
      return;
    }
    const wsId = activeWorkspaceIdRef.current || activeWorkspaceId || undefined;
    const controller = new AbortController();
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    let cancelled = false;

    const connect = () => {
      if (cancelled) return;
      void streamDocumentProgressSSE({
        workspaceId: wsId,
        signal: controller.signal,
        idleTimeoutMs: 45000,
        onEvent: (evt) => {
          if (cancelled) return;
          if (wsId && evt.workspace_id && evt.workspace_id !== wsId) return;
          setDocuments((prev) => {
            const idx = prev.findIndex((d) => d.id === evt.document_id);
            if (idx === -1) {
              // Surface live Google Drive download/import cards before listDocuments finishes
              if (evt.document_id.startsWith("gdrive:") && evt.status !== "completed" && evt.status !== "failed") {
                const synthetic: ManagedDocument = applyIngestionProgressEvent(
                  {
                    id: evt.document_id,
                    workspaceId: evt.workspace_id || wsId || "",
                    filename: evt.filename,
                    fileType: formatDocumentTypeLabel(evt.filename),
                    fileSizeBytes: Number(evt.total_bytes || 0),
                    source: "google_drive",
                    totalChunks: Number(evt.total_chunks || 0),
                    processedChunks: Number(evt.processed_chunks || 0),
                    selected: false,
                    status: "downloading" as ManagedDocument["status"],
                    currentStage: evt.stage,
                    progressPct: typeof evt.progress === "number" ? evt.progress : 0,
                    progressIndeterminate: evt.progress === null,
                    statusMessage: evt.message ?? null,
                  },
                  evt
                );
                return [synthetic, ...prev];
              }
              return prev;
            }
            if (evt.document_id.startsWith("gdrive:") && (evt.status === "completed" || evt.status === "failed")) {
              return prev.filter((d) => d.id !== evt.document_id);
            }
            let completedNow = false;
            const next = prev.map((d) => {
              if (d.id !== evt.document_id) return d;
              if (d.status !== "completed" && evt.status === "completed") {
                completedNow = true;
              }
              return applyIngestionProgressEvent(d, evt);
            });
            if (completedNow && authUserIdRef.current && wsId) {
              persistDocumentSelection(next, authUserIdRef.current, wsId);
              clearCachedDocumentSuggestionsForScope(`auth:${authUserIdRef.current}:${wsId}`);
            }
            return next;
          });
        },
        onError: () => {
          if (!cancelled && !controller.signal.aborted) {
            reconnectTimer = setTimeout(connect, 2500);
          }
        },
      });
    };

    connect();
    return () => {
      cancelled = true;
      if (reconnectTimer !== null) clearTimeout(reconnectTimer);
      controller.abort();
    };
  }, [activePollingDocKey, activeWorkspaceId, driveLiveSyncActive, isAuthenticated]);

  useEffect(() => {
    if (!isAuthenticated || !activePollingDocKey) {
      pollErrorCountRef.current = 0;
      return;
    }
    const activeIds = activePollingDocKey.split(",").filter(Boolean);
    if (activeIds.length === 0) return;

    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const runPoll = async () => {
      if (cancelled) return;
      const pollWs = activeWorkspaceIdRef.current;
      try {
        const statuses = await getDocumentsStatusBatch(activeIds);
        if (cancelled || pollWs !== activeWorkspaceIdRef.current) return;
        pollErrorCountRef.current = 0;

        if (statuses.length > 0) {
          const byId = new Map(statuses.map((s) => [s.document_id, s]));
          setDocuments((prev) => {
            let completedNow = false;
            const next = prev.map((d) => {
              const st = byId.get(d.id);
              if (!st) return d;
              if (d.status !== "completed" && st.status === "completed") {
                completedNow = true;
              }
              return mergeDocumentStatusUpdate(d, st);
            });
            if (completedNow && authUserIdRef.current && pollWs) {
              persistDocumentSelection(next, authUserIdRef.current, pollWs);
              clearCachedDocumentSuggestionsForScope(`auth:${authUserIdRef.current}:${pollWs}`);
            }
            return next;
          });
        }
      } catch {
        pollErrorCountRef.current = Math.min(4, pollErrorCountRef.current + 1);
      }

      if (!cancelled) {
        const nextDelayMs = Math.min(
          5000,
          1000 * Math.pow(1.5, pollErrorCountRef.current)
        );
        timer = setTimeout(() => void runPoll(), nextDelayMs);
      }
    };

    timer = setTimeout(() => void runPoll(), 750);
    return () => {
      cancelled = true;
      if (timer !== null) clearTimeout(timer);
    };
  }, [activePollingDocKey, isAuthenticated]);

  const refreshDriveFiles = useCallback(
    async (opts?: { folderId?: string; q?: string; append?: boolean; pageToken?: string }) => {
      if (!isAuthenticated) return;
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
    [driveFolderId, driveSearchQuery, isAuthenticated]
  );

  const handleConnectDriveOAuth = async (switchAccount = false) => {
    if (!isAuthenticated) return;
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
    if (!isAuthenticated) return;
    setGlobalError(null);
    try {
      const st = await disconnectDriveConnector();
      setDriveStatus(st);
      setDriveFiles([]);
      setDriveNextPageToken(null);
      const updatedProfile = await fetchAccountProfile().catch(() => null);
      if (updatedProfile) setAccount(reconcileAccountTheme(updatedProfile).account);
    } catch (err: any) {
      setGlobalError(err?.message || "Failed to disconnect Google Drive");
    }
  };

  const loadTelemetry = useCallback(async (wsId: string = activeWorkspaceIdRef.current) => {
    if (!isAuthenticated) return;
    const failedLabels: string[] = [];
    const safeFetch = <T,>(label: string, promise: Promise<T>, fallback: T): Promise<T> =>
      promise.catch((err) => {
        failedLabels.push(label);
        console.error(`Failed to load ${label}:`, err);
        return fallback;
      });
    const [s, t, ds, r, historyStats, gs] = await Promise.all([
      safeFetch("observability stats", fetchObservabilityStats(), null),
      safeFetch("recent traces", fetchRecentTraces(25), []),
      safeFetch("evaluation datasets", listEvalDatasets(), []),
      safeFetch("evaluation runs", listEvalRuns(wsId || undefined), []),
      safeFetch("evaluation history", fetchEvaluationHistoryStats(), null),
      fetchGuestEvalDataset().catch(() => []),
    ]);
    setStats(s);
    setTraces(t);
    setDatasets(ds);
    setRuns(r);
    setEvaluationHistoryStats(historyStats);
    setGoldenSamples(gs);
    if (failedLabels.length > 0) {
      setGlobalError(`Some telemetry data failed to load (${failedLabels.join(", ")}). Please retry.`);
    }
  }, [isAuthenticated]);

  useEffect(() => {
    if (bootstrapping) return;
    if (isGuest) {
      evalTabLoadedRef.current = false;
      if (activeTab === "eval") {
        fetchGuestEvalDataset()
          .then(setGoldenSamples)
          .catch(() => {});
        if (!benchmarkReport && !benchmarkLoading && !autoBenchStartedRef.current) {
          autoBenchStartedRef.current = true;
          setBenchmarkLoading(true);
          fetchGuestBenchmarkPreview()
            .then(setBenchmarkReport)
            .catch(() => {})
            .finally(() => setBenchmarkLoading(false));
        }
      }
      return;
    }
    if (activeTab === "documents") refreshDriveFiles();
    if (activeTab === "eval") {
      if (!evalTabLoadedRef.current) {
        evalTabLoadedRef.current = true;
        void loadTelemetry(activeWorkspaceIdRef.current);
      }
    } else {
      evalTabLoadedRef.current = false;
    }
  }, [activeTab, bootstrapping, isGuest, refreshDriveFiles, loadTelemetry, benchmarkReport, benchmarkLoading]);

  // Subscribe to module-level evaluation watcher cleanly (component unmount never pauses/cancels backend runs)
  useEffect(() => {
    return evaluationWatcher.subscribe((watchState) => {
      const snap = watchState.snapshot;
      if (snap) {
        setBenchmarkProgress((prev) => reconcileEvaluationSnapshot(prev, snap));
        const st = normalizeLifecycleStatus(snap.status);
        if (st === "pausing") {
          setPausingBenchmark(true);
        } else if (["paused", "running", "resuming", "completed", "partially_completed", "failed", "cancelled"].includes(st)) {
          setPausingBenchmark(false);
        }
        if (st === "cancelling" || st === "cancellation_requested") {
          setCancellingBenchmark(true);
        } else if (["cancelled", "completed", "partially_completed", "failed", "paused"].includes(st)) {
          setCancellingBenchmark(false);
        }
        if (st === "paused") {
          setActiveEvaluationRunId(snap.benchmark_id);
        } else if (["completed", "partially_completed", "failed", "cancelled"].includes(st)) {
          setBenchmarkReport(snap);
          setActiveEvaluationRunId(null);
        } else {
          setActiveEvaluationRunId(snap.benchmark_id);
        }
      }
      setBenchmarkLoading(watchState.isWatching);
      if (watchState.error) {
        setGlobalError(watchState.error);
      }
    });
  }, []);

  useEffect(() => {
    if (!isAuthenticated) {
      evaluationWatcher.stopLocalWatch(true);
      return;
    }

    const toSnapshot = (run: EvaluationRunSummary): BenchmarkRunResponse => ({
      benchmark_id: run.id,
      timestamp: run.started_at || run.created_at,
      total_test_samples: Number(run.configuration?.total_samples || run.progress?.total_cases || 0),
      strategy_summaries: run.strategy_summaries || [],
      recommended_strategy: run.recommended_strategy || "",
      summary_markdown_table: "",
      status: run.status as BenchmarkRunResponse["status"],
      lifecycle_state: run.lifecycle_state ?? undefined,
      is_partial: run.is_partial,
      started_at: run.started_at,
      paused_at: run.paused_at,
      resumed_at: run.resumed_at,
      active_execution_seconds: run.active_execution_seconds,
      paused_duration_seconds: run.paused_duration_seconds,
      wall_clock_seconds: run.wall_clock_seconds,
      cancel_requested_at: run.cancel_requested_at,
      cancelled_at: run.cancelled_at,
      completed_at: run.completed_at,
      lifecycle_epoch: run.lifecycle_epoch,
      last_transition_source: run.last_transition_source,
      last_transition_reason: run.last_transition_reason,
      progress: run.progress,
      error_details: run.error_details,
    });

    const activeRun = runs.find((run) =>
      ["queued", "running", "pausing", "pause_requested", "resuming", "resume_requested", "cancelling", "cancellation_requested"].includes(run.status)
    );
    if (activeRun) {
      evaluationWatcher.startWatch(activeRun.id, {
        workspaceId: activeWorkspaceIdRef.current || undefined,
        initialSnapshot: toSnapshot(activeRun),
        onSettled: async () => {
          await loadTelemetry(activeWorkspaceIdRef.current);
        },
      });
      return;
    }

    const pausedRun = runs[0]?.status === "paused" ? runs[0] : null;
    if (pausedRun) {
      const watchState = evaluationWatcher.getState();
      if (!watchState.isWatching && watchState.runId !== pausedRun.id) {
        evaluationWatcher.reconcileSnapshot(toSnapshot(pausedRun));
      }
    }
  }, [isAuthenticated, loadTelemetry, runs]);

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
    if (!isAuthenticated || wsId === activeWorkspaceIdRef.current) return;
    loadedConversationIdsRef.current.clear();
    setActiveSessionId("");
    setGreetingSessionKey(`draft-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`);
    setSearchSessions(null);
    activeWorkspaceIdRef.current = wsId;
    setActiveWorkspaceId(wsId);
    evaluationWatcher.stopLocalWatch(true);
    setRuns([]);
    setBenchmarkProgress(null);
    setBenchmarkReport(null);
    setActiveEvaluationRunId(null);
    setPausingBenchmark(false);
    setCancellingBenchmark(false);
    setBenchmarkLoading(false);
    if (routeConversationIdRef.current) {
      navigateConversationRoute(null, { replace: true });
    }
  };

  const handleCreateWorkspace = async (name: string) => {
    if (!isAuthenticated) return;
    const created = await createWorkspace(name);
    setWorkspaces((prev) => [...prev, created]);
    await handleSelectWorkspace(created.id);
  };

  const handleDeleteWorkspace = async (wsId: string) => {
    if (!isAuthenticated) return;
    await deleteWorkspace(wsId);
    const remaining = workspaces.filter((w) => w.id !== wsId);
    setWorkspaces(remaining);
    if (wsId === activeWorkspaceId && remaining[0]) {
      await handleSelectWorkspace(remaining[0].id);
    }
  };

  const handleUploadFiles = async (
    files: FileList | File[],
    chunkStrat: ChunkingStrategy = "recursive",
    throwOnError = false
  ) => {
    setGlobalError(null);
    if (!isAuthenticated && !isGuest) {
      setGlobalError(authStatus === "error" ? authError || "Session unavailable. Retry sign-in." : "Restoring your session. Please try again shortly.");
      if (throwOnError) throw new Error("Your account session is not ready.");
      return;
    }
    const MAX_UPLOAD_MB = 50;
    const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;

    const fileList = Array.from(files || []);
    if (fileList.length === 0) return;

    for (const file of fileList) {
      if (file.size === 0) {
        const msg = `File '${file.name}' is empty (0 bytes).`;
        setGlobalError(msg);
        if (throwOnError) throw new Error(msg);
        return;
      }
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
      const filesArray = Array.from(fileList);
      setGuestUploading(true);

      // Prepare independent two-phase transfer items immediately
      const prepared = filesArray.map((file, idx) => {
        const suffix =
          typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
            ? crypto.randomUUID()
            : `${Date.now()}-${idx}-${Math.random().toString(36).slice(2, 8)}`;
        const clientDocId = `gdoc-${suffix}`;
        const localId = `guest-upload-${clientDocId}`;
        const item = createUploadTransferItem({
          localId,
          workspaceId: gid,
          filename: file.name,
          fileType: formatDocumentTypeLabel(file.name),
          fileSizeBytes: file.size,
          strategy: chunkStrat,
          idempotencyKey: clientDocId,
        });
        uploadRetryFileMapRef.current.set(localId, file);
        return { file, clientDocId, localId, item };
      });
      setUploadTransfers((prev) => [...prepared.map((p) => p.item), ...prev]);

      // Open single guest SSE subscription before XHR transfers start so no stage event is missed
      if (guestSseAbortRef.current) {
        guestSseAbortRef.current.abort();
      }
      const sseController = new AbortController();
      guestSseAbortRef.current = sseController;
      void streamGuestDocumentProgressSSE({
        signal: sseController.signal,
        idleTimeoutMs: 60000,
        onEvent: (evt) => {
          setDocuments((prev) => {
            const idx = prev.findIndex((d) => d.id === evt.document_id);
            if (idx === -1) {
              const matching = prepared.find((p) => p.clientDocId === evt.document_id);
              const base: ManagedDocument = {
                id: evt.document_id,
                workspaceId: gid,
                filename: evt.filename || matching?.file.name || "guest_doc",
                fileType: formatDocumentTypeLabel(evt.filename || matching?.file.name || "file"),
                fileSizeBytes: Number(evt.total_bytes || matching?.file.size || 0),
                source: "local",
                totalChunks: Number(evt.total_chunks || 0),
                processedChunks: Number(evt.processed_chunks || 0),
                selected: false,
                strategy: chunkStrat,
                status: "queued",
                currentStage: evt.stage,
                progressPct: typeof evt.progress === "number" ? evt.progress : 5,
                uploadCompleted: true,
                statusMessage: evt.message ?? null,
              };
              return [applyIngestionProgressEvent(base, evt), ...prev];
            }
            return prev.map((d) =>
              d.id === evt.document_id ? applyIngestionProgressEvent(d, evt) : d
            );
          });
          setTrackedProcessingDocIds((prev) =>
            prev.includes(evt.document_id) ? prev : [evt.document_id, ...prev]
          );
          setDismissedProcessingIds((prev) => prev.filter((id) => id !== evt.document_id));
        },
      });

      let firstGuestErr: Error | null = null;
      const runGuestSingle = async (entry: (typeof prepared)[number]) => {
        const ctrl = new AbortController();
        uploadAbortMapRef.current.set(entry.localId, ctrl);
        try {
          const uploaded = await guestUploadDocumentWithProgress(entry.file, gid, chunkStrat, {
            clientDocumentId: entry.clientDocId,
            signal: ctrl.signal,
            onProgress: (p) => {
              setUploadTransfers((prev) =>
                prev.map((t) =>
                  t.localId === entry.localId
                    ? applyUploadTransferProgress(t, p.loadedBytes, p.totalBytes)
                    : t
                )
              );
              // Once all bytes reach the server, transition smoothly to Phase 2 card
              if (p.percentage >= 100) {
                setUploadTransfers((prev) => prev.filter((t) => t.localId !== entry.localId));
                setDocuments((prev) => {
                  if (prev.some((d) => d.id === entry.clientDocId)) return prev;
                  return [
                    {
                      id: entry.clientDocId,
                      workspaceId: gid,
                      filename: entry.file.name,
                      fileType: formatDocumentTypeLabel(entry.file.name),
                      fileSizeBytes: entry.file.size,
                      source: "local",
                      totalChunks: 0,
                      processedChunks: 0,
                      selected: false,
                      strategy: chunkStrat,
                      status: "queued",
                      currentStage: "document_received",
                      progressPct: 5,
                      uploadCompleted: true,
                      statusMessage: "Upload complete. Starting server ingestion...",
                    },
                    ...prev,
                  ];
                });
                setTrackedProcessingDocIds((prev) =>
                  prev.includes(entry.clientDocId) ? prev : [entry.clientDocId, ...prev]
                );
              }
            },
          });
          clearCachedDocumentSuggestionsForScope(`guest:${gid}`);
          setUploadTransfers((prev) => prev.filter((t) => t.localId !== entry.localId));
          uploadRetryFileMapRef.current.delete(entry.localId);
          setDocuments((prev) => {
            const exists = prev.some((d) => d.id === uploaded.document_id);
            const completedDoc: ManagedDocument = {
              id: uploaded.document_id,
              workspaceId: gid,
              filename: uploaded.filename,
              fileType: uploaded.file_type,
              fileSizeBytes: uploaded.file_size_bytes,
              source: "local",
              totalChunks: uploaded.total_chunks,
              processedChunks: uploaded.total_chunks,
              selected: true,
              strategy: chunkStrat,
              status: "completed",
              currentStage: "ready",
              progressPct: 100,
              progressIndeterminate: false,
              uploadCompleted: true,
              statusMessage: "Successfully indexed and ready for search.",
            };
            if (exists) {
              return prev.map((d) =>
                d.id === uploaded.document_id ? { ...d, ...completedDoc } : d
              );
            }
            return [completedDoc, ...prev];
          });
          setTrackedProcessingDocIds((prev) =>
            prev.includes(uploaded.document_id) ? prev : [uploaded.document_id, ...prev]
          );
        } catch (err: any) {
          const isAbort = err?.name === "AbortError" || ctrl.signal.aborted;
          const msg = isAbort ? "Upload cancelled" : err?.message || "Temporary guest file upload failed.";
          if (!isAbort && !firstGuestErr) {
            firstGuestErr = err instanceof Error ? err : new Error(msg);
          }
          setUploadTransfers((prev) => prev.filter((t) => t.localId !== entry.localId));
          setDocuments((prev) => {
            const exists = prev.some((d) => d.id === entry.clientDocId);
            if (exists) {
              return prev.map((d) =>
                d.id === entry.clientDocId
                  ? {
                      ...d,
                      status: isAbort ? "cancelled" : "failed",
                      errorDetails: isAbort ? null : msg,
                      progressIndeterminate: false,
                    }
                  : d
              );
            }
            return [
              {
                id: entry.clientDocId,
                workspaceId: gid,
                filename: entry.file.name,
                fileType: formatDocumentTypeLabel(entry.file.name),
                fileSizeBytes: entry.file.size,
                source: "local",
                totalChunks: 0,
                processedChunks: 0,
                selected: false,
                strategy: chunkStrat,
                status: isAbort ? "cancelled" : "failed",
                currentStage: isAbort ? "cancelled" : "failed",
                progressPct: 0,
                errorDetails: isAbort ? null : msg,
              },
              ...prev,
            ];
          });
          setTrackedProcessingDocIds((prev) =>
            prev.includes(entry.clientDocId) ? prev : [entry.clientDocId, ...prev]
          );
        } finally {
          uploadAbortMapRef.current.delete(entry.localId);
        }
      };

      try {
        await Promise.all(prepared.map((entry) => runGuestSingle(entry)));
        if (firstGuestErr) {
          const errToReport: Error = firstGuestErr;
          setGlobalError(errToReport.message);
          if (throwOnError) throw errToReport;
        }
      } finally {
        setGuestUploading(false);
        setTimeout(() => {
          if (guestSseAbortRef.current === sseController) {
            sseController.abort();
            guestSseAbortRef.current = null;
          }
        }, 1200);
      }
      return;
    }

    let firstError: Error | null = null;
    const uploadWorkspaceId = activeWorkspaceIdRef.current || activeWorkspaceId || workspaces[0]?.id || "";
    const filesArray = Array.from(fileList);
    setAuthUploading(true);

    const runSingleTransfer = async (
      file: File,
      localId: string,
      idempotencyKey: string,
      strategyToUse: ChunkingStrategy
    ) => {
      const controller = new AbortController();
      uploadAbortMapRef.current.set(localId, controller);
      uploadRetryFileMapRef.current.set(localId, file);

      try {
        const res = await uploadDocumentWithProgress(
          file,
          strategyToUse,
          uploadWorkspaceId || undefined,
          account?.preferences.default_chunk_size || 500,
          true,
          {
            idempotencyKey,
            signal: controller.signal,
            onProgress: (evt) => {
              setUploadTransfers((prev) =>
                prev.map((item) =>
                  item.localId === localId
                    ? applyUploadTransferProgress(item, evt.loadedBytes, evt.totalBytes)
                    : item
                )
              );
            },
          }
        );

        uploadAbortMapRef.current.delete(localId);
        uploadRetryFileMapRef.current.delete(localId);
        setUploadTransfers((prev) => prev.filter((item) => item.localId !== localId));

        setTrackedProcessingDocIds((prev) =>
          prev.includes(res.document_id) ? prev : [res.document_id, ...prev]
        );
        setDismissedProcessingIds((prev) => prev.filter((id) => id !== res.document_id));

        const queuedDoc: ManagedDocument = {
          id: res.document_id,
          workspaceId: uploadWorkspaceId,
          filename: res.filename || file.name,
          fileType: formatDocumentTypeLabel(file.name).toLowerCase(),
          fileSizeBytes: file.size,
          source: "local",
          totalChunks: res.total_chunks || 0,
          processedChunks: 0,
          selected: res.status === "completed",
          strategy: strategyToUse,
          status: (res.status as ManagedDocument["status"]) || "queued",
          currentStage: res.status === "completed" ? "ready" : "uploaded",
          progressPct: res.status === "completed" ? 100 : 5,
          jobId: res.job_id ?? null,
          createdAt: new Date().toISOString(),
        };

        setDocuments((prev) => {
          const exists = prev.some((d) => d.id === queuedDoc.id);
          return exists
            ? prev.map((d) => (d.id === queuedDoc.id ? { ...d, ...queuedDoc } : d))
            : [queuedDoc, ...prev];
        });
      } catch (err: any) {
        uploadAbortMapRef.current.delete(localId);
        if (err?.name === "AbortError") {
          uploadRetryFileMapRef.current.delete(localId);
          setUploadTransfers((prev) =>
            prev.map((item) =>
              item.localId === localId ? { ...item, phase: "cancelled" } : item
            )
          );
          return;
        }
        const msg = err?.message || `Upload failed for ${file.name}`;
        setUploadTransfers((prev) =>
          prev.map((item) =>
            item.localId === localId
              ? { ...item, phase: "upload_failed", errorMessage: msg }
              : item
          )
        );
        setGlobalError(msg);
        if (!firstError) firstError = err instanceof Error ? err : new Error(msg);
      }
    };

    try {
      const prepared = filesArray.map((file) => {
        const rand =
          typeof crypto !== "undefined" && crypto.randomUUID
            ? crypto.randomUUID()
            : `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
        const localId = `upload_${rand}`;
        const idempotencyKey = `up_${rand}`;
        const item = createUploadTransferItem({
          localId,
          workspaceId: uploadWorkspaceId,
          filename: file.name,
          fileSizeBytes: file.size,
          strategy: chunkStrat,
          idempotencyKey,
        });
        return { file, localId, idempotencyKey, item };
      });

      setUploadTransfers((prev) => [...prepared.map((p) => p.item), ...prev]);

      // Upload up to 2 files concurrently so multi-PDF drops stay fast without saturating bandwidth
      const concurrency = 2;
      let cursor = 0;
      const runWorker = async () => {
        while (cursor < prepared.length) {
          const entry = prepared[cursor++];
          await runSingleTransfer(entry.file, entry.localId, entry.idempotencyKey, chunkStrat);
        }
      };
      await Promise.all(
        Array.from({ length: Math.min(concurrency, prepared.length) }, () => runWorker())
      );

      if (authUserIdRef.current && uploadWorkspaceId) {
        clearCachedDocumentSuggestionsForScope(`auth:${authUserIdRef.current}:${uploadWorkspaceId}`);
      }
      if (uploadWorkspaceId && activeWorkspaceIdRef.current === uploadWorkspaceId) {
        const latestDocs = await listDocuments(uploadWorkspaceId);
        if (activeWorkspaceIdRef.current === uploadWorkspaceId) {
          setDocuments((prev) => {
            const prevSelected = new Map(prev.map((d) => [d.id, d.selected]));
            const prevMap = new Map(prev.map((d) => [d.id, d]));
            const merged = latestDocs.map((d) => {
              const local = prevMap.get(d.id);
              const keepMoreRecentState =
                local &&
                ((local.status === "completed" && d.status !== "completed") ||
                  (isDocumentActivelyProcessing(d.status) &&
                    isDocumentActivelyProcessing(local.status) &&
                    local.progressPct > d.progressPct))
                  ? {
                      status: local.status,
                      progressPct: local.progressPct,
                      currentStage: local.currentStage,
                      processedChunks: local.processedChunks,
                      totalChunks: local.totalChunks,
                      completedAt: local.completedAt,
                    }
                  : {};
              return {
                ...d,
                ...keepMoreRecentState,
                selected: prevSelected.get(d.id) ?? d.selected,
              };
            });
            return authUserIdRef.current
              ? restoreDocumentSelection(merged, authUserIdRef.current, uploadWorkspaceId)
              : merged;
          });
        }
      }
    } finally {
      setAuthUploading(false);
    }
    if (firstError && throwOnError) {
      throw firstError;
    }
  };
  handleUploadFilesRef.current = (fl: FileList | File[]) => handleUploadFiles(fl);

  const handleCancelUploadTransfer = useCallback((localId: string) => {
    const controller = uploadAbortMapRef.current.get(localId);
    if (controller) {
      controller.abort();
    } else {
      setUploadTransfers((prev) => prev.filter((item) => item.localId !== localId));
    }
  }, []);

  const handleDismissUploadTransfer = useCallback((localId: string) => {
    uploadAbortMapRef.current.delete(localId);
    uploadRetryFileMapRef.current.delete(localId);
    setUploadTransfers((prev) => prev.filter((item) => item.localId !== localId));
  }, []);

  const handleRetryUploadTransfer = useCallback(
    async (localId: string) => {
      const file = uploadRetryFileMapRef.current.get(localId);
      const item = uploadTransfers.find((u) => u.localId === localId);
      if (!file || !item) return;
      setUploadTransfers((prev) =>
        prev.map((u) =>
          u.localId === localId
            ? { ...u, phase: "uploading", loadedBytes: 0, uploadPercentage: 0, errorMessage: null }
            : u
        )
      );
      const controller = new AbortController();
      uploadAbortMapRef.current.set(localId, controller);
      try {
        const res = await uploadDocumentWithProgress(
          file,
          item.strategy,
          item.workspaceId || undefined,
          account?.preferences.default_chunk_size || 500,
          true,
          {
            idempotencyKey: item.idempotencyKey,
            signal: controller.signal,
            onProgress: (evt) => {
              setUploadTransfers((prev) =>
                prev.map((u) =>
                  u.localId === localId
                    ? applyUploadTransferProgress(u, evt.loadedBytes, evt.totalBytes)
                    : u
                )
              );
            },
          }
        );
        uploadAbortMapRef.current.delete(localId);
        uploadRetryFileMapRef.current.delete(localId);
        setUploadTransfers((prev) => prev.filter((u) => u.localId !== localId));
        setTrackedProcessingDocIds((prev) =>
          prev.includes(res.document_id) ? prev : [res.document_id, ...prev]
        );
        if (item.workspaceId && activeWorkspaceIdRef.current === item.workspaceId) {
          const refreshed = await listDocuments(item.workspaceId);
          if (activeWorkspaceIdRef.current === item.workspaceId) {
            const uid = authUserIdRef.current;
            setDocuments(uid ? restoreDocumentSelection(refreshed, uid, item.workspaceId) : refreshed);
          }
        }
      } catch (err: any) {
        uploadAbortMapRef.current.delete(localId);
        if (err?.name === "AbortError") return;
        const msg = err?.message || `Retry failed for ${file.name}`;
        setUploadTransfers((prev) =>
          prev.map((u) =>
            u.localId === localId ? { ...u, phase: "upload_failed", errorMessage: msg } : u
          )
        );
      }
    },
    [account?.preferences.default_chunk_size, uploadTransfers]
  );

  const handleCancelDocumentProcessing = useCallback(async (docId: string) => {
    try {
      const st = await cancelDocumentProcessing(docId);
      setDocuments((prev) =>
        prev.map((d) => (d.id === docId ? mergeDocumentStatusUpdate(d, st) : d))
      );
    } catch (err: any) {
      setGlobalError(err?.message || "Failed to cancel document processing");
    }
  }, []);

  const handleDismissProcessedCard = useCallback((docId: string) => {
    setDismissedProcessingIds((prev) => (prev.includes(docId) ? prev : [...prev, docId]));
    setTrackedProcessingDocIds((prev) => prev.filter((id) => id !== docId));
  }, []);

  const handleDeleteDocument = async (docId: string) => {
    if (isGuest) {
      const gid = getGuestSessionId();
      await guestDeleteDocument(docId, gid);
      clearCachedDocumentSuggestionsForScope(`guest:${gid}`);
      setDocuments((prev) => prev.filter((d) => d.id !== docId));
      return;
    }
    if (!isAuthenticated) return;
    await deleteDocument(docId);
    if (authUserIdRef.current && activeWorkspaceIdRef.current) {
      clearCachedDocumentSuggestionsForScope(
        `auth:${authUserIdRef.current}:${activeWorkspaceIdRef.current}`
      );
    }
    setDocuments((prev) => {
      const next = prev.filter((d) => d.id !== docId);
      if (authUserIdRef.current && activeWorkspaceIdRef.current) persistDocumentSelection(next, authUserIdRef.current, activeWorkspaceIdRef.current);
      return next;
    });
  };

  const handleClearGuestSession = async () => {
    if (!isGuest) return;
    const gid = getGuestSessionId();
    await guestClearSession(gid);
    clearCachedDocumentSuggestionsForScope(`guest:${gid}`);
    conversationCache.clearUser("guest");
    setSessions([]);
    setSearchSessions(null);
    setMessagesById({});
    messagesByIdRef.current = {};
    setHasOlderById({});
    setActiveSessionId("");
    setGreetingSessionKey(`draft-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`);
    setDocuments([]);
    guestSessionRef.current = "";
  };

  const handlePrefetchSession = useCallback(
    (convId: string) => {
      if (isGuest || !isAuthenticated || !convId || convId.startsWith("temp-") || convId.startsWith("pending-")) {
        return;
      }
      const scopeUser = authUserIdRef.current;
      if (!scopeUser || streamingConvIdRef.current === convId) return;
      const meta = sessionsRef.current.find((s) => s.id === convId);
      const cached = conversationCache.getThread(scopeUser, convId);
      if (conversationCache.isFresh(cached, meta?.messageCount)) {
        return;
      }
      void conversationCache
        .loadThread({
          userId: scopeUser,
          conversationId: convId,
          needDetails: !meta,
          expectedMessageCount: meta?.messageCount,
          pageSize: INITIAL_MESSAGE_PAGE_SIZE,
          mapMessages: mapPersistedMessages,
          isPrefetch: true,
        })
        .then((entry) => {
          if (scopeUser !== authUserIdRef.current) return;
          messagesByIdRef.current = { ...messagesByIdRef.current, [convId]: entry.messages };
          setMessagesById((prev) =>
            prev[convId] === entry.messages ? prev : { ...prev, [convId]: entry.messages }
          );
          setHasOlderById((prev) =>
            prev[convId] === entry.hasMoreOlder ? prev : { ...prev, [convId]: entry.hasMoreOlder }
          );
          loadedConversationIdsRef.current.add(convId);
        })
        .catch(() => {});
    },
    [isGuest, isAuthenticated]
  );

  const handleSelectSession = useCallback(
    async (convId: string) => {
      const tSwitch = typeof performance !== "undefined" ? performance.now() : 0;
      setSelectedContext("");
      setActiveSessionId(convId);
      setActiveTab("ask");
      const scopeUser = authUserIdRef.current || "guest";
      const meta = sessionsRef.current.find((session) => session.id === convId);
      if (!isGuest) {
        const cached = conversationCache.getThread(scopeUser, convId);
        if (cached) {
          if (messagesByIdRef.current[convId] !== cached.messages) {
            messagesByIdRef.current = { ...messagesByIdRef.current, [convId]: cached.messages };
            setMessagesById((prev) => ({ ...prev, [convId]: cached.messages }));
            setHasOlderById((prev) => ({ ...prev, [convId]: cached.hasMoreOlder }));
          }
          setConversationLoadingId(null);
          if (typeof performance !== "undefined") {
            recordPerfMetric("conv_switch", performance.now() - tSwitch, { cached: true });
          }
        } else if (!messagesByIdRef.current[convId] && streamingConvIdRef.current !== convId) {
          setConversationLoadingId(convId);
        } else {
          setConversationLoadingId(null);
        }
        if (routeConversationIdRef.current !== convId) {
          navigateConversationRoute(convId);
        }
      } else {
        setConversationLoadingId(null);
      }
      if (meta?.isUnread) {
        commitSessions((prev) => prev.map((session) => session.id === convId ? { ...session, isUnread: false } : session));
        void updateConversationState(convId, { is_unread: false }).catch(() => {});
      }
    },
    [isGuest, navigateConversationRoute, commitSessions]
  );

  // New Chat cleanly returns Ask to the original hero landing state
  const handleNewSession = useCallback(() => {
    setSelectedContext("");
    setActiveSessionId("");
    setConversationLoadingId(null);
    setQuery("");
    setGreetingSessionKey(`draft-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`);
    setActiveTab("ask");
    if (routeConversationIdRef.current) {
      navigateConversationRoute(null);
    }
  }, [navigateConversationRoute]);

  const handleLoadOlderMessages = async () => {
    const conversationId = activeSessionId;
    const sessionMeta = sessionsRef.current.find((item) => item.id === conversationId);
    const currentMessages = messagesByIdRef.current[conversationId] || EMPTY_THREAD;
    const scopeUser = authUserIdRef.current || "guest";
    const cached = conversationCache.getThread(scopeUser, conversationId);
    const hasMore =
      hasOlderById[conversationId] ??
      cached?.hasMoreOlder ??
      Boolean(sessionMeta?.messageCount && sessionMeta.messageCount > currentMessages.length);
    if (!conversationId || !hasMore || loadingOlderMessages || currentMessages.length === 0) return;

    setLoadingOlderMessages(true);
    try {
      const beforeId = cached?.oldestMessageId || currentMessages[0]?.id;
      const olderMessages = await getConversationMessages(conversationId, {
        limit: OLDER_MESSAGE_PAGE_SIZE,
        beforeMessageId: beforeId,
      });
      const older = mapPersistedMessages(olderMessages);
      const moreAvailable = olderMessages.length >= OLDER_MESSAGE_PAGE_SIZE;
      updateThreadMessages(
        conversationId,
        (prev) => {
          const unique = new Map([...older, ...prev].map((message) => [message.id, message]));
          return [...unique.values()];
        },
        { hasMoreOlder: moreAvailable }
      );
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) clearExpiredAccountState();
      else setGlobalError(error instanceof Error ? error.message : "Couldn’t load earlier messages.");
    } finally {
      setLoadingOlderMessages(false);
    }
  };

  // Sync external Next.js pathname transitions (e.g. /eval or /auth/callback -> /)
  useEffect(() => {
    const extracted = extractConversationIdFromPath(pathname);
    setRouteConversationId((prev) => (prev === extracted ? prev : extracted));
  }, [pathname]);

  // Sync browser Back / Forward history changes instantaneously without reloading
  useEffect(() => {
    const onPopState = () => {
      const nextConvId = extractConversationIdFromPath(window.location.pathname);
      setRouteConversationId(nextConvId);
      const sp = new URLSearchParams(window.location.search);
      const reqTab = sp.get("tab");
      if (reqTab === "vault") {
        setActiveTab("documents");
      } else if (reqTab && ["ask", "documents", "eval", "settings"].includes(reqTab)) {
        setActiveTab(reqTab as ActiveTab);
      } else {
        setActiveTab("ask");
      }
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  useEffect(() => {
    const routeRequest = ++conversationRouteLoadRef.current;
    const isCurrentRouteRequest = () => routeRequest === conversationRouteLoadRef.current;
    const targetConvId = routeConversationId;
    const prevConvId = prevRouteConversationIdRef.current;
    prevRouteConversationIdRef.current = targetConvId;

    if (!targetConvId) {
      if (activeRouteFetchConvRef.current && authUserIdRef.current) {
        conversationCache.cancelLoad(authUserIdRef.current, activeRouteFetchConvRef.current);
        activeRouteFetchConvRef.current = null;
      }
      setConversationLoadingId(null);
      setActiveSessionId("");
      if (prevConvId !== null) {
        setGreetingSessionKey(`draft-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`);
        setActiveTab("ask");
      }
      return;
    }
    if (bootstrapping || authStatus === "loading") return;
    if (!isAuthenticated) {
      router.replace(`/auth?mode=login&next=${encodeURIComponent(`/c/${targetConvId}`)}`);
      return;
    }

    const requestedUserId = authUserIdRef.current;
    if (activeRouteFetchConvRef.current && activeRouteFetchConvRef.current !== targetConvId) {
      conversationCache.cancelLoad(requestedUserId, activeRouteFetchConvRef.current);
      activeRouteFetchConvRef.current = null;
    }

    setActiveTab("ask");
    setSelectedContext("");
    setActiveSessionId(targetConvId);

    if (streamingConvIdRef.current === targetConvId) {
      setConversationLoadingId(null);
      return;
    }

    const convMeta = sessionsRef.current.find((session) => session.id === targetConvId);
    const cached = conversationCache.getThread(requestedUserId, targetConvId);
    if (cached) {
      if (messagesByIdRef.current[targetConvId] !== cached.messages) {
        messagesByIdRef.current = { ...messagesByIdRef.current, [targetConvId]: cached.messages };
        setMessagesById((prev) => ({ ...prev, [targetConvId]: cached.messages }));
        setHasOlderById((prev) => ({ ...prev, [targetConvId]: cached.hasMoreOlder }));
      }
      loadedConversationIdsRef.current.add(targetConvId);
      setConversationLoadingId(null);
      if (conversationCache.isFresh(cached, convMeta?.messageCount)) {
        return;
      }
    } else if (messagesByIdRef.current[targetConvId] && loadedConversationIdsRef.current.has(targetConvId)) {
      setConversationLoadingId(null);
      return;
    } else {
      setConversationLoadingId(targetConvId);
    }

    activeRouteFetchConvRef.current = targetConvId;
    const showLoader = !cached;

    void (async () => {
      try {
        const entry = await conversationCache.loadThread({
          userId: requestedUserId,
          conversationId: targetConvId,
          needDetails: !convMeta,
          expectedMessageCount: convMeta?.messageCount,
          pageSize: INITIAL_MESSAGE_PAGE_SIZE,
          mapMessages: mapPersistedMessages,
          isPrefetch: false,
        });
        if (!isCurrentRouteRequest() || requestedUserId !== authUserIdRef.current) return;

        if (!sessionsRef.current.some((session) => session.id === targetConvId) && entry.details) {
          const details = entry.details;
          const hydratedMeta: ChatSession = {
            id: details.id,
            workspaceId: details.workspace_id,
            title: details.title,
            messages: EMPTY_THREAD,
            updatedAt: details.updated_at,
            messageCount: details.message_count,
            isPinned: Boolean(details.is_pinned),
            isUnread: Boolean(details.is_unread),
            isArchived: Boolean(details.is_archived),
            pinnedAt: details.pinned_at || null,
          };
          commitSessions((prev) => [hydratedMeta, ...prev.filter((session) => session.id !== targetConvId)]);
        }

        messagesByIdRef.current = { ...messagesByIdRef.current, [targetConvId]: entry.messages };
        setMessagesById((prev) => ({ ...prev, [targetConvId]: entry.messages }));
        setHasOlderById((prev) => ({ ...prev, [targetConvId]: entry.hasMoreOlder }));
        loadedConversationIdsRef.current.add(targetConvId);
      } catch (error) {
        if (!isCurrentRouteRequest() || requestedUserId !== authUserIdRef.current) return;
        if (error instanceof DOMException && error.name === "AbortError") return;
        if ((error as any)?.name === "AbortError") return;
        if (error instanceof ApiError && error.status === 401) {
          router.replace(`/auth?mode=login&next=${encodeURIComponent(`/c/${targetConvId}`)}`);
          return;
        }
        if (!cached) {
          setGlobalError(
            error instanceof ApiError && error.status === 404
              ? "That conversation is unavailable or you don’t have access to it."
              : error instanceof Error
                ? error.message
                : "Couldn’t load this conversation."
          );
          navigateConversationRoute(null, { replace: true });
        }
      } finally {
        if (activeRouteFetchConvRef.current === targetConvId) {
          activeRouteFetchConvRef.current = null;
        }
        if (isCurrentRouteRequest() && showLoader) {
          setConversationLoadingId((curr) => (curr === targetConvId ? null : curr));
        }
      }
    })();

    return () => {
      if (routeRequest === conversationRouteLoadRef.current) conversationRouteLoadRef.current += 1;
    };
  }, [routeConversationId, bootstrapping, authStatus, isAuthenticated, router, navigateConversationRoute, commitSessions]);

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
      historyOverride?: ChatHistoryItem[];
      selectedContext?: string;
      suggestionEvidence?: import("@/lib/types").SuggestionProvenanceInput;
      knowledgeModeOverride?: KnowledgeMode;
    } = {}
  ) => {
    if (!isAuthenticated && !isGuest) {
      setGlobalError(authStatus === "error" ? authError || "Session unavailable. Retry sign-in." : "Restoring your session. Please try again shortly.");
      return;
    }
    const promptText = (overridePrompt ?? query).trim();
    const contextText = options.selectedContext;
    if (!promptText || isLoading || (submittingRef.current && !options.replaceMessageId)) return;
    const requestKnowledgeMode = normalizeKnowledgeMode(
      options.knowledgeModeOverride ?? knowledgeModeRef.current
    );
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
    const currentThread = messagesByIdRef.current[targetConvId] || EMPTY_THREAD;
    const existingHistory = options.historyOverride ?? serializeThreadHistory(currentThread, 8);

    try {
      const needsNewConversation = (!targetConvId || targetConvId === "draft") && !options.replaceMessageId;
      if (needsNewConversation) {
        const pendingId = `${isGuest ? "temp" : "pending"}-${Date.now()}`;
        targetConvId = pendingId;
        commitSessions((prev) => [
          {
            id: pendingId,
            workspaceId: activeWorkspaceIdRef.current || undefined,
            title: promptText.slice(0, 56),
            messages: EMPTY_THREAD,
            updatedAt: messageCreatedAt,
            messageCount: 2,
          },
          ...prev,
        ], { persistSnapshot: false });
        updateThreadMessages(pendingId, () => [userMsg, assistantPlaceholder], {
          hasMoreOlder: false,
          knownMessageCount: 2,
        });
        setActiveSessionId(targetConvId);
      } else {
        updateThreadMessages(targetConvId, (current) =>
          options.replaceMessageId
            ? [
                ...current
                  .slice(0, current.findIndex((message) => message.id === options.replaceMessageId) + 1)
                  .map((message) =>
                    message.id === options.replaceMessageId ? { ...message, content: promptText } : message
                  ),
                assistantPlaceholder,
              ]
            : [...current, userMsg, assistantPlaceholder]
        );
        commitSessions((prev) =>
          prev.map((s) =>
            s.id === targetConvId
              ? {
                  ...s,
                  title: options.replaceMessageId
                    ? s.title
                    : (messagesByIdRef.current[targetConvId]?.length || 0) <= 2 && s.title === "New Conversation"
                      ? promptText.slice(0, 60)
                      : s.title,
                  updatedAt: messageCreatedAt,
                  messageCount: options.replaceMessageId
                    ? s.messageCount
                    : (s.messageCount || 0) + 2,
                }
              : s
          )
        );
      }
      streamingConvIdRef.current = targetConvId;
      streamingTextRef.current = "";
      setStreamingText("");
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
        const scopeUser = authUserIdRef.current || "guest";
        const transferred = messagesByIdRef.current[pendingId] || [userMsg, assistantPlaceholder];
        conversationCache.invalidateThread(scopeUser, pendingId);
        conversationCache.updateMessages(scopeUser, created.id, () => transferred, {
          hasMoreOlder: false,
          knownMessageCount: 2,
        });
        const nextMap = { ...messagesByIdRef.current };
        delete nextMap[pendingId];
        nextMap[created.id] = transferred;
        messagesByIdRef.current = nextMap;
        setMessagesById(nextMap);
        setHasOlderById((prev) => ({ ...prev, [created.id]: false }));
        loadedConversationIdsRef.current.add(created.id);
        commitSessions((prev) => prev.map((s) => s.id === pendingId
          ? { ...s, id: created.id, workspaceId: created.workspace_id, title: created.title, updatedAt: created.updated_at, messageCount: 2 }
          : s));
        setActiveSessionId(created.id);
        streamingConvIdRef.current = created.id;
        navigateConversationRoute(created.id, { replace: true });
      }

      const noDocumentsSelected = selectedFiles.length === 0 && !options.suggestionEvidence;
      const effectiveKnowledgeMode: KnowledgeMode = noDocumentsSelected
        ? "general_ai"
        : requestKnowledgeMode;
      const isGeneralAiMode = effectiveKnowledgeMode === "general_ai";
      const onlyOneDoc = !isGeneralAiMode && selectedFiles.length === 1 ? selectedFiles[0].id : undefined;
      const activeDocIds = !isGeneralAiMode && selectedFiles.length > 0 ? selectedFiles.map((d) => d.id) : undefined;
      const scopedSuggestionEvidence = isGeneralAiMode ? undefined : options.suggestionEvidence;

      const updateAssistantStage = (stageMsg: string, stageId: string) => {
        updateThreadMessages(targetConvId, (current) =>
          current.map((m) =>
            m.id === assistantMsgId ? { ...m, streamStage: stageMsg, streamStageId: stageId } : m
          )
        );
      };

      const updateAssistantContent = (visibleText: string) => {
        streamingTextRef.current = visibleText;
        setStreamingText(visibleText);
      };

      let activeStreamer: SmoothTextStreamer | null = null;
      const streamStartedAt = typeof performance !== "undefined" ? performance.now() : 0;
      let firstTokenRecorded = false;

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
              knowledgeMode: effectiveKnowledgeMode,
              topK,
              documentId: onlyOneDoc,
              documentIds: activeDocIds,
              suggestionEvidence: scopedSuggestionEvidence,
              signal: controller.signal,
            },
            {
              onStatus: (st) => updateAssistantStage(st.message, st.stage),
              onToken: (delta) => {
                if (!firstTokenRecorded && typeof performance !== "undefined") {
                  firstTokenRecorded = true;
                  recordPerfMetric("chat_ttft", performance.now() - streamStartedAt, { guest: true });
                }
                streamer.push(delta);
              },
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
            const fullAnswer =
              typeof meta.normalized_content === "string" && meta.normalized_content.trim()
                ? meta.normalized_content
                : streamer.getFullText();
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
                tags: ["guest", meta.conversation_mode || "rag", `mode:${meta.knowledge_mode_used || effectiveKnowledgeMode}`],
                metadata: {
                  knowledge_mode: meta.knowledge_mode_used || effectiveKnowledgeMode,
                  mode_telemetry: meta.mode_telemetry || null,
                  policy_compliance: meta.policy_compliance || null,
                },
                mode_telemetry: meta.mode_telemetry || null,
                policy_compliance: meta.policy_compliance || null,
                token_usage: {
                  prompt_tokens: 0,
                  completion_tokens: 0,
                  total_tokens: 0,
                  estimated_cost_usd: 0,
                },
              },
            ]);
            updateThreadMessages(targetConvId, (current) =>
              current.map((m) =>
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
                        source_types: meta.source_types || [],
                        knowledge_mode_used: meta.knowledge_mode_used || effectiveKnowledgeMode,
                        selected_knowledge_mode:
                          meta.selected_knowledge_mode || meta.provenance?.selected_knowledge_mode || null,
                        response_type: meta.response_type || meta.provenance?.response_type || null,
                        grounding_status:
                          meta.grounding_status || meta.provenance?.grounding_status || null,
                        retrieval_performed:
                          meta.retrieval_performed ?? meta.provenance?.retrieval_performed ?? null,
                        response_format: meta.response_format || null,
                        response_intent: meta.response_intent || null,
                        quality_evaluation: meta.quality_evaluation || null,
                        provenance: meta.provenance || meta.guardrails?.provenance || null,
                        retrieval_count: latestSources.length,
                        strategy_used: meta.strategy || strategy,
                        query_mode_used: meta.query_mode || queryMode,
                        sub_queries: [],
                        execution_trace: meta.execution_trace || ["mode:ephemeral_guest"],
                        suggested_follow_ups: [],
                        execution_time_ms: meta.latency_ms || 0,
                        mode_telemetry: meta.mode_telemetry || null,
                        policy_compliance: meta.policy_compliance || null,
                      },
                    }
                  : m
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
                knowledgeMode: effectiveKnowledgeMode,
                topK,
                documentId: onlyOneDoc,
                documentIds: activeDocIds,
                suggestionEvidence: scopedSuggestionEvidence,
                signal: controller.signal,
              },
              {
                onStatus: (st) => updateAssistantStage(st.message, st.stage),
                onToken: (delta) => {
                  if (!firstTokenRecorded && typeof performance !== "undefined") {
                    firstTokenRecorded = true;
                    recordPerfMetric("chat_ttft", performance.now() - streamStartedAt, { guest: false });
                  }
                  streamer.push(delta);
                },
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
              const fullAnswer =
                typeof meta.normalized_content === "string" && meta.normalized_content.trim()
                  ? meta.normalized_content
                  : streamer.getFullText();
              const metaUserId =
                typeof meta.user_message_id === "string" && meta.user_message_id
                  ? meta.user_message_id
                  : null;
              const metaAssistantId =
                typeof meta.assistant_message_id === "string" && meta.assistant_message_id
                  ? meta.assistant_message_id
                  : null;
              updateThreadMessages(targetConvId, (current) =>
                current.map((m) => {
                  if (metaUserId && !options.replaceMessageId && m.id === userMsgId) {
                    return { ...m, id: metaUserId };
                  }
                  if (m.id === assistantMsgId) {
                    return {
                      ...m,
                      id: metaAssistantId || m.id,
                      content: fullAnswer,
                      responseMeta: {
                          answer: fullAnswer,
                          conversation_id: targetConvId,
                          sources: latestSources,
                          citations: meta.citations || latestCitations,
                          guardrails: meta.guardrails || null,
                          model: meta.model || "groq",
                          conversation_mode: meta.conversation_mode || "rag",
                          source_types: meta.source_types || [],
                          knowledge_mode_used: meta.knowledge_mode_used || effectiveKnowledgeMode,
                          selected_knowledge_mode:
                            meta.selected_knowledge_mode || meta.provenance?.selected_knowledge_mode || null,
                          response_type: meta.response_type || meta.provenance?.response_type || null,
                          grounding_status:
                            meta.grounding_status || meta.provenance?.grounding_status || null,
                          retrieval_performed:
                            meta.retrieval_performed ?? meta.provenance?.retrieval_performed ?? null,
                          response_format: meta.response_format || null,
                          response_intent: meta.response_intent || null,
                          quality_evaluation: meta.quality_evaluation || null,
                          provenance: meta.provenance || meta.guardrails?.provenance || null,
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
                          mode_telemetry: meta.mode_telemetry || null,
                          policy_compliance: meta.policy_compliance || null,
                        },
                      };
                    }
                    return m;
                  })
                );
              loadedConversationIdsRef.current.add(targetConvId);
              evalTabLoadedRef.current = false;
              void fetchRecentTraces(25).then(setTraces).catch(() => {});
              if (typeof performance !== "undefined") {
                recordPerfMetric("chat_total", performance.now() - streamStartedAt, {
                  mode: meta.conversation_mode || "rag",
                  strategy: meta.strategy || strategy,
                });
              }
            }
          } else {
            const resp = await sendChatCompletion({
              message: promptText,
              selectedContext: contextText,
              conversationId: targetConvId,
              workspaceId: sessionsRef.current.find((s) => s.id === targetConvId)?.workspaceId || activeWorkspaceId || undefined,
              history: existingHistory,
              replaceMessageId: options.replaceMessageId,
              strategy,
              queryMode,
              knowledgeMode: effectiveKnowledgeMode,
              topK,
              documentId: onlyOneDoc,
              documentIds: activeDocIds,
              suggestionEvidence: scopedSuggestionEvidence,
              signal: controller.signal,
            });
            updateThreadMessages(targetConvId, (current) =>
              current.map((m) =>
                m.id === assistantMsgId ? { ...m, content: resp.answer, responseMeta: resp } : m
              )
            );
            loadedConversationIdsRef.current.add(targetConvId);
            evalTabLoadedRef.current = false;
            void fetchRecentTraces(25).then(setTraces).catch(() => {});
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
        const partialContent = streamingTextRef.current;
        updateThreadMessages(targetConvId, (current) =>
          current.map((m) => {
            if (m.id !== assistantMsgId) return m;
            const preserved = m.content || partialContent;
            if (cancelled && preserved) {
              return { ...m, content: preserved };
            }
            return {
              ...m,
              content: preserved,
              errorMessage: cancelled ? "Generation cancelled by user." : errText,
            };
          })
        );
      }
    } finally {
      submittingRef.current = false;
      abortControllerRef.current = null;
      streamingConvIdRef.current = null;
      streamingTextRef.current = "";
      setStreamingText("");
      setStreamingMessageId(null);
      setIsLoading(false);
    }
  };

  const handleEditMessage = async (messageId: string, content: string) => {
    if (isLoading || submittingRef.current) throw new Error("Wait for the current response to finish before editing.");
    const currentMessages = activeSessionId ? (messagesByIdRef.current[activeSessionId] || EMPTY_THREAD) : EMPTY_THREAD;
    if (!activeSessionId || currentMessages.length === 0) throw new Error("Open a conversation before editing a message.");
    const messageIndex = currentMessages.findIndex((message) => message.id === messageId && message.role === "user");
    if (messageIndex < 0) throw new Error("This message is no longer available.");
    const history = serializeThreadHistory(currentMessages.slice(0, messageIndex), 8);
    const originalMessage = currentMessages[messageIndex];
    const selectedContextForMessage = originalMessage.selectedContext;
    const localUserTurnIndex = currentMessages
      .slice(0, messageIndex + 1)
      .filter((m) => m.role === "user").length - 1;

    const resolvePersistedMessageId = async (): Promise<string> => {
      const serverMessages = await getConversationMessages(activeSessionId, { limit: 100 });
      const serverUsers = serverMessages.filter((m: any) => m && m.role === "user");
      const byIndex = serverUsers[localUserTurnIndex];
      if (byIndex?.id && (byIndex.content === originalMessage.content || !originalMessage.content)) {
        return String(byIndex.id);
      }
      const reversedMatch = [...serverUsers].reverse().find((m: any) => m.content === originalMessage.content && m.id);
      if (reversedMatch?.id) return String(reversedMatch.id);
      if (byIndex?.id) return String(byIndex.id);
      throw new Error("Could not locate this message in conversation history. Refresh the page and try again.");
    };

    submittingRef.current = true;
    try {
      let targetMessageId = messageId;
      if (!isGuest) {
        if (/^u-\d+$/.test(targetMessageId)) {
          targetMessageId = await resolvePersistedMessageId();
          updateThreadMessages(activeSessionId, (current) =>
            current.map((m) => (m.id === messageId ? { ...m, id: targetMessageId } : m))
          );
        }
        try {
          await editConversationMessage(activeSessionId, targetMessageId, content);
        } catch (editErr: any) {
          if (editErr?.status === 404) {
            const syncedId = await resolvePersistedMessageId();
            updateThreadMessages(activeSessionId, (current) =>
              current.map((m) => (m.id === targetMessageId ? { ...m, id: syncedId } : m))
            );
            targetMessageId = syncedId;
            await editConversationMessage(activeSessionId, targetMessageId, content);
          } else {
            throw editErr;
          }
        }
      }
      void handleSubmitQuery(content, {
        replaceMessageId: targetMessageId,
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
    commitSessions((items) => items.map((item) => item.id === id ? { ...item, ...next } : item));
    try {
      const updated = await updateConversationState(id, state);
      if (state.is_pinned !== undefined) {
        commitSessions((items) => items.map((item) =>
          item.id === id ? { ...item, pinnedAt: updated.pinned_at || null } : item
        ));
      }
    } catch (error) {
      commitSessions((items) => items.map((item) => item.id === id ? { ...item, ...previous } : item));
      throw error;
    }
  };

  const handleSavePreferences = async (
    newPrefs: RagvionPreferences,
    options?: { allowThemeUpdate?: boolean }
  ) => {
    const normalizedMode = normalizeKnowledgeMode(
      newPrefs.knowledge_mode ?? knowledgeModeRef.current
    );
    const updatedPrefs: RagvionPreferences = {
      ...newPrefs,
      knowledge_mode: normalizedMode,
    };
    if (normalizedMode !== knowledgeModeRef.current) {
      knowledgeModeChangeSeqRef.current += 1;
      knowledgeModeRef.current = normalizedMode;
      setKnowledgeMode(normalizedMode);
      persistKnowledgeMode(normalizedMode);
    }
    if (accountRef.current) {
      const nextAccount: UserAccountState = {
        ...accountRef.current,
        preferences: updatedPrefs,
      };
      accountRef.current = nextAccount;
      setAccount(nextAccount);
    }
    await enqueuePreferencesSave(updatedPrefs, options);
  };

  const handleChangeKnowledgeMode = (nextMode: KnowledgeMode) => {
    const normalizedMode = normalizeKnowledgeMode(nextMode);
    knowledgeModeChangeSeqRef.current += 1;
    knowledgeModeRef.current = normalizedMode;
    setKnowledgeMode(normalizedMode);
    persistKnowledgeMode(normalizedMode);
    const currentAccount = accountRef.current;
    if (currentAccount) {
      const nextPrefs: RagvionPreferences = {
        ...currentAccount.preferences,
        knowledge_mode: normalizedMode,
      };
      const nextAccount: UserAccountState = {
        ...currentAccount,
        preferences: nextPrefs,
      };
      accountRef.current = nextAccount;
      setAccount(nextAccount);
      if (isAuthenticated) {
        void enqueuePreferencesSave(nextPrefs).catch(() => {});
      }
    }
  };

  const handleSelectTheme = async (nextTheme: ThemeMode) => {
    setTheme(nextTheme);
    const currentAccount = accountRef.current;
    const nextPrefs = currentAccount
      ? {
          ...currentAccount.preferences,
          theme: nextTheme,
          knowledge_mode: knowledgeModeRef.current,
        }
      : null;
    if (currentAccount && nextPrefs) {
      const nextAccount = { ...currentAccount, preferences: nextPrefs };
      accountRef.current = nextAccount;
      setAccount(nextAccount);
    }
    if (nextPrefs && isAuthenticated) {
      await enqueuePreferencesSave(nextPrefs, {
        allowThemeUpdate: true,
      }).catch(() => {});
    }
  };

  const handleUploadAvatar = async (file: File) => {
    if (!isAuthenticated) return;
    const updated = await uploadUserAvatar(file);
    setAccount(reconcileAccountTheme(updated).account);
  };

  const handleRemoveAvatar = async () => {
    if (!isAuthenticated) return;
    const updated = await removeUserAvatar();
    setAccount(reconcileAccountTheme(updated).account);
  };

  const handleToggleSidebarCollapse = useCallback(() => {
    setSidebarCollapsed((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem("ragvion_sidebar_collapsed", String(next));
      } catch {}
      return next;
    });
  }, []);

  const handleSearchSessions = useCallback(
    (q: string) => {
      setSessionSearch(q);
      if (searchDebounceRef.current) {
        clearTimeout(searchDebounceRef.current);
      }
      if (!q.trim()) {
        searchSeqRef.current += 1;
        setSearchSessions(null);
        setIsSearchingSessions(false);
        return;
      }
      if (authStatus === "loading" || authStatus === "error" || isGuest) {
        setSearchSessions(null);
        setIsSearchingSessions(false);
        return;
      }

      const seq = ++searchSeqRef.current;
      setIsSearchingSessions(true);

      searchDebounceRef.current = setTimeout(async () => {
        try {
          const convs = await listConversations(activeWorkspaceId || undefined, q.trim());
          if (seq !== searchSeqRef.current) return;
          setSearchSessions(
            convs.map((c: any) => ({
              id: c.id,
              workspaceId: c.workspace_id,
              title: c.title,
              messages: EMPTY_THREAD,
              updatedAt: c.updated_at,
              messageCount: c.message_count,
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
      }, 160);
    },
    [authStatus, isGuest, activeWorkspaceId]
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
    if (!isAuthenticated) return;
    await authLogout();
    clearExpiredAccountState();
    setGreetingSessionKey(`draft-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`);
    if (routeConversationIdRef.current) navigateConversationRoute(null, { replace: true });
    setActiveTab("ask");
  };

  const handleDeleteAccount = async () => {
    if (!isAuthenticated) return;
    await deleteUserAccount();
    clearExpiredAccountState();
    router.replace("/auth?mode=login");
  };

  return (
    <div className="h-[100dvh] w-full flex overflow-hidden bg-alabaster text-ink">
      {/* Persistent Claude-Inspired Left Sidebar + Mobile Drawer */}
      <Sidebar
        authStatus={authStatus}
        authError={authError}
        onRetryAuth={retryAuthInitialization}
        conversationsLoading={conversationInitStatus === "initializing" && sessions.length === 0}
        conversationInitStatus={conversationInitStatus}
        conversationRefreshStatus={conversationRefreshStatus}
        conversationInitError={conversationInitError}
        onRetryConversations={() => {
          const uid = authUserIdRef.current;
          const wsId = activeWorkspaceIdRef.current;
          if (uid && wsId) {
            void syncWorkspaceConversations(wsId, uid, {
              mode: sessions.length > 0 ? "background" : "init",
            });
          }
        }}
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
        isLanding={activeSession.messages.length === 0 && conversationLoadingId !== activeSessionId}
        onSelectSession={handleSelectSession}
        onPrefetchSession={handlePrefetchSession}
        onRenameSession={async (id, title) => {
          await renameConversation(id, title);
          commitSessions((prev) => prev.map((s) => (s.id === id ? { ...s, title } : s)));
        }}
        onUpdateSessionState={handleUpdateConversationState}
        onDeleteSession={async (id) => {
          await deleteConversation(id);
          conversationCache.invalidateThread(authUserIdRef.current || "guest", id);
          const nextMessages = { ...messagesByIdRef.current };
          delete nextMessages[id];
          messagesByIdRef.current = nextMessages;
          setMessagesById(nextMessages);
          commitSessions((prev) => prev.filter((s) => s.id !== id));
          loadedConversationIdsRef.current.delete(id);
          if (activeSessionId === id) {
            setActiveSessionId("");
            setGreetingSessionKey(`draft-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`);
            if (routeConversationIdRef.current === id) navigateConversationRoute(null, { replace: true });
          }
        }}
        onClearGuestSession={handleClearGuestSession}
        isGuest={isGuest}
        userName={account?.name || ""}
        userEmail={account?.email || ""}
        avatarUrl={account?.avatar_url}
        onSignOut={handleSignOut}
      />

      {/* Right Main Workspace */}
      <div className="relative flex-1 min-w-0 min-h-0 flex flex-col overflow-hidden">
        <AmbientGradient
          variant={
            activeTab === "settings"
              ? "none"
              : activeTab === "ask"
              ? activeSession.messages.length === 0
                ? "primary"
                : "active"
              : "minimal"
          }
        />
        {/* Compact Mobile-Only Header (< 768px) */}
        <header className="relative z-10 md:hidden shrink-0 pt-[env(safe-area-inset-top)] border-b border-[var(--border-subtle)] bg-sidebar/75 backdrop-blur-sm">
          <div className="h-14 px-3 grid grid-cols-[40px_minmax(0,1fr)_40px] items-center gap-2">
          <button
            type="button"
            onClick={() => setMobileDrawerOpen(true)}
            aria-label="Open navigation menu"
            className="w-10 h-10 shrink-0 rounded-lg inline-flex items-center justify-center text-ink hover:bg-[var(--surface-hover)] cursor-pointer transition-colors"
          >
            <Menu className="w-5 h-5" />
          </button>
          <div className="min-w-0 flex items-center justify-center">
            {activeTab !== "ask" ? (
              <button
                type="button"
                onClick={handleBack}
                className="inline-flex h-10 max-w-full items-center justify-center gap-1.5 rounded-lg px-2.5 text-[13px] font-medium text-ink hover:bg-[var(--surface-hover)] cursor-pointer transition-colors"
              >
                <ArrowLeft className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span className="truncate">Back</span>
              </button>
            ) : activeSessionId ? (
              <span
                title={activeSession.title}
                className="block max-w-full text-center text-[13px] font-medium text-ink truncate px-1"
              >
                {activeSession.title || "Conversation"}
              </span>
            ) : null}
          </div>
          <button
            type="button"
            onClick={handleNewSession}
            aria-label="New chat"
            className="w-10 h-10 shrink-0 rounded-lg inline-flex items-center justify-center text-ink hover:bg-[var(--surface-hover)] cursor-pointer transition-colors"
          >
            <Plus className="w-5 h-5" />
          </button>
          </div>
        </header>

        {activeTab !== "ask" && (
          <div className="relative z-10 hidden md:flex h-12 shrink-0 items-center px-6 border-b border-[var(--border-subtle)]">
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
          <div className="ragvion-banner-enter shrink-0 max-w-4xl w-full mx-auto px-4 pt-3">
            <div className="px-3.5 py-2 rounded-xl bg-amber-500/10 border border-amber-500/25 text-xs text-amber-400 flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>Backend API unreachable. Check server status and retry.</span>
            </div>
          </div>
        )}

        {globalError && (
          <div className="ragvion-banner-enter shrink-0 max-w-4xl w-full mx-auto px-4 pt-3">
            <div className="p-3 rounded-xl bg-red-500/10 border border-red-500/25 text-xs text-red-400 flex items-start justify-between gap-3">
              <span className="flex items-start gap-2 min-w-0 flex-1 [overflow-wrap:anywhere]">
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{globalError}</span>
              </span>
              <button type="button" onClick={() => setGlobalError(null)} className="ragvion-btn underline cursor-pointer shrink-0">
                Dismiss
              </button>
            </div>
          </div>
        )}

        {activeTab === "ask" && (
          <div className="relative z-10 flex-1 min-h-0 flex flex-col">
          <ErrorBoundary sectionName="Chat View">
          <UnifiedAskView
            isGuest={isGuest}
            conversationInitialized={conversationInitialized}
            activeSession={activeSession}
            isConversationLoading={conversationLoadingId === activeSessionId}
            hasOlderMessages={Boolean(
              hasOlderById[activeSessionId] ??
              (activeSession.messageCount && activeSession.messageCount > activeSession.messages.length)
            )}
            loadingOlderMessages={loadingOlderMessages}
            onLoadOlderMessages={handleLoadOlderMessages}
            getSavedScrollState={getSavedScrollState}
            onSaveScrollState={handleSaveScrollState}
            greetingSessionKey={greetingSessionKey}
            initialGreeting={greetingSessionKey === initialGreetingSessionKey ? initialGreeting : null}
            documents={documents}
            documentsLoading={documentsLoading}
            onToggleDocument={toggleDocumentSelection}
            suggestionMode={suggestionMode}
            documentSuggestions={docSuggestions}
            documentSuggestionItems={docSuggestionItems}
            suggestionError={suggestionError}
            onRetryDocumentSuggestions={handleRetryDocumentSuggestions}
            query={query}
            onChangeQuery={setQuery}
            onSubmitQuery={handleSubmitQuery}
            selectedContext={selectedContext}
            onClearSelectedContext={handleClearSelectedContextMemo}
            onAskAboutSelection={handleAskAboutSelection}
            onStopGeneration={handleStopGenerationMemo}
            onRetryPrompt={(prompt, userMessageId) =>
              userMessageId ? handleEditMessage(userMessageId, prompt) : handleSubmitQuery(prompt)
            }
            onEditMessage={handleEditMessage}
            isLoading={isLoading}
            streamingMessageId={streamingMessageId}
            streamingText={streamingText}
            onFeedback={handleFeedbackMemo}
            onOpenDocuments={handleOpenDocumentsTab}
            onOpenGoogleDrive={handleOpenGoogleDriveTab}
            onOpenGitHub={handleOpenGitHubTab}
            onOpenNotion={handleOpenNotionTab}
            onOpenWebCrawler={handleOpenWebCrawlerTab}
            onUploadLocalFiles={handleUploadLocalFilesMemo}
            strategy={strategy}
            onChangeStrategy={setStrategy}
            queryMode={queryMode}
            onChangeQueryMode={setQueryMode}
            knowledgeMode={knowledgeMode}
            onChangeKnowledgeMode={handleChangeKnowledgeMode}
            topK={topK}
            onChangeTopK={setTopK}
            userName={account?.name || ""}
            getGuestSessionId={getGuestSessionId}
          />
          </ErrorBoundary>
          </div>
        )}

        {activeTab === "documents" && (
          <div key="tab-documents" className="relative z-10 ragvion-view-enter flex-1 min-h-0 overflow-y-auto overscroll-contain">
            {authStatus === "loading" ? (
              <div className="max-w-4xl w-full mx-auto px-5 md:px-10 py-8 space-y-4" aria-label="Restoring documents">
                <div className="h-8 w-56 rounded ragvion-skeleton" />
                <div className="h-28 rounded-2xl ragvion-skeleton" />
              </div>
            ) : authStatus === "error" ? (
              <div className="max-w-4xl w-full mx-auto px-5 md:px-10 py-8">
                <p className="text-sm text-secondary">Couldn’t restore your session. {authError}</p>
                <button type="button" onClick={retryAuthInitialization} className="mt-2 text-sm underline cursor-pointer">Retry session</button>
              </div>
            ) : isGuest || !account ? (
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
                      if (e.target.files && e.target.files.length > 0) {
                        const selected = Array.from(e.target.files);
                        e.target.value = "";
                        void handleUploadFiles(selected);
                      }
                    }}
                    className="hidden"
                  />
                  <button
                    type="button"
                    onClick={() => guestFileInputRef.current?.click()}
                    className="ragvion-card-interactive w-full p-8 rounded-xl border border-dashed border-[var(--border-subtle)] bg-alabaster/60 hover:bg-alabaster flex flex-col items-center gap-2 cursor-pointer"
                  >
                    <Upload className="w-6 h-6" />
                    <span className="text-sm font-semibold text-ink">
                      {guestUploading
                        ? "Uploading — drop or select more files anytime"
                        : "Upload Temporary PDF, DOCX, CSV, XLSX, TXT, or MD"}
                    </span>
                    <span className="text-xs text-muted">Isolated per guest tab &middot; 30-minute TTL &middot; zero DB persistence</span>
                  </button>

                  {(() => {
                    const guestTransfers = uploadTransfers.filter((u) => !u.dismissed);
                    const trackedSet = new Set(trackedProcessingDocIds);
                    const dismissedSet = new Set(dismissedProcessingIds);
                    const guestProgressCards = documents.filter(
                      (d) => !dismissedSet.has(d.id) && (isDocumentActivelyProcessing(d.status) || trackedSet.has(d.id))
                    );
                    if (guestTransfers.length === 0 && guestProgressCards.length === 0) return null;
                    const guestSummary = computeWeightedBatchProgress(guestTransfers, guestProgressCards);
                    return (
                      <div className="space-y-2.5 pt-1">
                        <UploadBatchSummary
                          summary={guestSummary}
                          title="Temporary Document Progress"
                          onDismissCompleted={() => {
                            for (const doc of guestProgressCards) {
                              if (doc.status === "completed") {
                                handleDismissProcessedCard(doc.id);
                              }
                            }
                          }}
                        >
                          {guestTransfers.map((item) => (
                            <UploadTransferCard
                              key={item.localId}
                              item={item}
                              onCancel={handleCancelUploadTransfer}
                              onDismiss={handleDismissUploadTransfer}
                            />
                          ))}
                          {guestProgressCards.map((doc) => (
                            <DocumentProcessingCard
                              key={doc.id}
                              doc={doc}
                              onDismiss={handleDismissProcessedCard}
                            />
                          ))}
                        </UploadBatchSummary>
                      </div>
                    );
                  })()}

                  {documents.length > 0 && (
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2">
                      {documents.map((doc) => (
                        <div
                          key={doc.id}
                          className="ragvion-card-interactive ragvion-section-reveal p-3.5 rounded-xl bg-alabaster border border-[var(--border-subtle)] flex items-center justify-between gap-2"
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
              <ErrorBoundary sectionName="Documents Vault">
              <VaultView
                workspaces={workspaces}
                activeWorkspaceId={activeWorkspaceId}
                onSelectWorkspace={handleSelectWorkspace}
                onCreateWorkspace={handleCreateWorkspace}
                onDeleteWorkspace={handleDeleteWorkspace}
                documents={documents}
                onToggleDocument={toggleDocumentSelection}
                onUploadFiles={(files, strat) => handleUploadFiles(files, strat, true)}
                onCancelDocumentProcessing={handleCancelDocumentProcessing}
                activeUploads={uploadTransfers}
                trackedProcessingDocIds={trackedProcessingDocIds}
                dismissedProcessingIds={dismissedProcessingIds}
                onCancelUpload={handleCancelUploadTransfer}
                onRetryUpload={handleRetryUploadTransfer}
                onDismissUpload={handleDismissUploadTransfer}
                onDismissProcessedCard={handleDismissProcessedCard}
                onRechunkDocuments={async (docIds, strat) => {
                  setGlobalError(null);
                  for (const id of docIds) {
                    try {
                      await rechunkDocument(id, strat, true);
                      if (authUserIdRef.current && activeWorkspaceIdRef.current) {
                        clearCachedDocumentSuggestionsForScope(
                          `auth:${authUserIdRef.current}:${activeWorkspaceIdRef.current}`
                        );
                      }
                      setTrackedProcessingDocIds((prev) =>
                        prev.includes(id) ? prev : [id, ...prev]
                      );
                      setDismissedProcessingIds((prev) => prev.filter((x) => x !== id));
                      setDocuments((prev) =>
                        prev.map((d) =>
                          d.id === id
                            ? {
                                ...d,
                                strategy: strat,
                                status: "queued",
                                currentStage: "uploaded",
                                progressPct: 5,
                                totalChunks: 0,
                                processedChunks: 0,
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
                  if (authUserIdRef.current && activeWorkspaceIdRef.current) {
                    clearCachedDocumentSuggestionsForScope(
                      `auth:${authUserIdRef.current}:${activeWorkspaceIdRef.current}`
                    );
                  }
                  setTrackedProcessingDocIds((prev) =>
                    prev.includes(docId) ? prev : [docId, ...prev]
                  );
                  setDismissedProcessingIds((prev) => prev.filter((x) => x !== docId));
                  setDocuments((prev) =>
                    prev.map((d) =>
                      d.id === docId
                        ? {
                            ...d,
                            status: "queued",
                            currentStage: "uploaded",
                            progressPct: 5,
                            processedChunks: 0,
                            errorDetails: null,
                          }
                        : d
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
                  setDriveLiveSyncActive(true);
                  try {
                    const cfg = await getDrivePickerConfig();
                    const picked = await openGoogleDrivePicker(cfg);
                    if (picked.length > 0) {
                      await batchImportGoogleDriveFiles({
                        fileIds: picked.map((p) => p.id),
                        workspaceId: activeWorkspaceId || undefined,
                        strategy: strat,
                      });
                      if (activeWorkspaceId) setLoadedDocuments(await listDocuments(activeWorkspaceId), activeWorkspaceId);
                      await refreshDriveFiles();
                    }
                  } catch (err: any) {
                    setGlobalError(err.message || "Google Picker failed");
                  } finally {
                    setDriveLiveSyncActive(false);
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
                  setDriveLiveSyncActive(true);
                  try {
                    await batchImportGoogleDriveFiles({
                      fileIds: fids,
                      workspaceId: activeWorkspaceId || undefined,
                      strategy: strat,
                    });
                    if (activeWorkspaceId) setLoadedDocuments(await listDocuments(activeWorkspaceId), activeWorkspaceId);
                    await refreshDriveFiles();
                  } catch (err: any) {
                    setGlobalError(err?.message || "Google Drive batch import failed");
                  } finally {
                    setDriveLiveSyncActive(false);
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
                  setDriveLiveSyncActive(true);
                  try {
                    await syncGoogleDrive({
                      folderId: driveFolderId && driveFolderId !== "root" ? driveFolderId : undefined,
                      workspaceId: activeWorkspaceId || undefined,
                      strategy: strat,
                    });
                    if (activeWorkspaceId) setLoadedDocuments(await listDocuments(activeWorkspaceId), activeWorkspaceId);
                    await refreshDriveFiles();
                  } catch (err: any) {
                    setGlobalError(err?.message || "Google Drive sync failed");
                  } finally {
                    setDriveLiveSyncActive(false);
                  }
                }}
                onRefreshDrive={() => refreshDriveFiles()}
                onImportDriveFile={async (fid, strat) => {
                  setGlobalError(null);
                  setImportingId(fid);
                  setDriveLiveSyncActive(true);
                  try {
                    await importGoogleDriveFile(fid, strat);
                    if (activeWorkspaceId) setLoadedDocuments(await listDocuments(activeWorkspaceId), activeWorkspaceId);
                    await refreshDriveFiles();
                  } catch (err: any) {
                    setGlobalError(err?.message || "Google Drive file import failed");
                  } finally {
                    setImportingId(null);
                    setDriveLiveSyncActive(false);
                  }
                }}
                onDocumentsChanged={async () => {
                  if (activeWorkspaceId) {
                    if (authUserIdRef.current) {
                      clearCachedDocumentSuggestionsForScope(
                        `auth:${authUserIdRef.current}:${activeWorkspaceId}`
                      );
                    }
                    setLoadedDocuments(await listDocuments(activeWorkspaceId), activeWorkspaceId);
                    forceRefreshSuggestionRef.current = true;
                    setSuggestionRefreshNonce((prev) => prev + 1);
                  }
                }}
                driveLoading={driveLoading}
                importingId={importingId}
              />
              </ErrorBoundary>
            )}
          </div>
        )}

        {activeTab === "eval" && (
          <div key="tab-eval" className="relative z-10 ragvion-view-enter flex-1 min-h-0 overflow-y-auto overscroll-contain">
            <ErrorBoundary sectionName="Evaluation & Observability">
            <TelemetryView
              isGuest={isGuest}
              stats={stats}
              traces={isGuest ? guestTraces : traces}
              datasets={datasets}
              goldenSamples={goldenSamples}
              runs={runs}
              evaluationHistoryStats={evaluationHistoryStats}
              sessionEvaluations={sessionEvaluationsMemo}
              benchmarkReport={benchmarkReport}
              benchmarkProgress={benchmarkProgress}
              pausingBenchmark={pausingBenchmark}
              cancellingBenchmark={cancellingBenchmark}
              onRunBenchmark={async (dsId) => {
                if (benchmarkLoading || resumeInFlightRef.current) return;
                setGlobalError(null);
                setPausingBenchmark(false);
                setCancellingBenchmark(false);
                try {
                  if (isGuest) {
                    setBenchmarkLoading(true);
                    try {
                      const rep = await runGuestEvaluationBenchmark();
                      setBenchmarkReport(rep);
                    } finally {
                      setBenchmarkLoading(false);
                    }
                  } else {
                    const wsId = activeWorkspaceId || undefined;
                    setBenchmarkLoading(true);
                    const queued = await enqueueEvaluationBenchmark(dsId, wsId);
                    evaluationWatcher.startWatch(queued.benchmark_id, {
                      workspaceId: wsId,
                      initialSnapshot: queued,
                      onSettled: async (rep) => {
                        await loadTelemetry(wsId || "");
                        if (rep.status === "failed") {
                          setGlobalError(`Evaluation failed: ${rep.error_details || "No cases completed."}`);
                        }
                      },
                    });
                  }
                } catch (err: any) {
                  setBenchmarkLoading(false);
                  setGlobalError(err?.message || "Evaluation benchmark failed");
                }
              }}
              onPauseBenchmark={activeEvaluationRunId ? async () => {
                if (pauseInFlightRef.current || pausingBenchmark || cancellingBenchmark || !activeEvaluationRunId) return;
                pauseInFlightRef.current = true;
                setGlobalError(null);
                setPausingBenchmark(true);
                try {
                  const res = await pauseEvaluationRun(activeEvaluationRunId, activeWorkspaceId || undefined);
                  evaluationWatcher.reconcileSnapshot(res);
                  if (res.status === "paused") {
                    setPausingBenchmark(false);
                    setBenchmarkLoading(false);
                    await loadTelemetry(activeWorkspaceId || "");
                  }
                } catch (err: any) {
                  setPausingBenchmark(false);
                  setGlobalError(err?.message || "Could not pause evaluation run.");
                } finally {
                  pauseInFlightRef.current = false;
                }
              } : undefined}
              onCancelBenchmark={activeEvaluationRunId ? async () => {
                if (cancelInFlightRef.current || cancellingBenchmark || !activeEvaluationRunId) return;
                cancelInFlightRef.current = true;
                setGlobalError(null);
                setPausingBenchmark(false);
                setCancellingBenchmark(true);
                try {
                  const res = await cancelEvaluationRun(activeEvaluationRunId, activeWorkspaceId || undefined);
                  evaluationWatcher.reconcileSnapshot(res);
                  if (res.status === "cancelled") {
                    setBenchmarkReport(res);
                    setActiveEvaluationRunId(null);
                    setBenchmarkLoading(false);
                    setCancellingBenchmark(false);
                    await loadTelemetry(activeWorkspaceId || "");
                  }
                } catch (err: any) {
                  setCancellingBenchmark(false);
                  setGlobalError(err?.message || "Could not cancel evaluation run.");
                } finally {
                  cancelInFlightRef.current = false;
                }
              } : undefined}
              onResumeBenchmark={async (runId) => {
                if (resumeInFlightRef.current || cancellingBenchmark || !runId) return;
                resumeInFlightRef.current = true;
                setGlobalError(null);
                setPausingBenchmark(false);
                setCancellingBenchmark(false);
                const wsId = activeWorkspaceId || undefined;
                try {
                  const resumed = await enqueueResumeEvaluationRun(runId, { workspaceId: wsId });
                  evaluationWatcher.reconcileSnapshot(resumed);
                  if (
                    resumed.status &&
                    ["completed", "partially_completed", "failed", "cancelled"].includes(resumed.status)
                  ) {
                    await loadTelemetry(wsId || "");
                  } else {
                    evaluationWatcher.startWatch(runId, {
                      workspaceId: wsId,
                      initialSnapshot: resumed,
                      onSettled: async () => {
                        await loadTelemetry(wsId || "");
                      },
                    });
                  }
                } catch (err: any) {
                  setGlobalError(err?.message || "Could not resume evaluation run.");
                } finally {
                  resumeInFlightRef.current = false;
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
            </ErrorBoundary>
          </div>
        )}

        {activeTab === "settings" && (
          <div key="tab-settings" className="relative z-10 ragvion-view-enter flex-1 min-h-0 overflow-y-auto overscroll-contain">
            {authStatus === "loading" ? (
              <div className="max-w-3xl mx-auto px-5 py-10 space-y-3" aria-label="Restoring account settings">
                <div className="h-8 w-48 rounded ragvion-skeleton" />
                <div className="h-24 rounded-2xl ragvion-skeleton" />
              </div>
            ) : authStatus === "error" ? (
              <div className="max-w-3xl mx-auto px-5 py-10">
                <p className="text-sm text-secondary">Couldn’t restore your session. {authError}</p>
                <button type="button" onClick={retryAuthInitialization} className="mt-2 text-sm underline cursor-pointer">Retry session</button>
              </div>
            ) : isGuest || !account ? (
              <GuestSignInGate
                title="Account & Saved Preferences"
                description="You are currently browsing in ephemeral Guest Mode. Sign in or create an account to manage persistent retrieval defaults, Google Drive credentials, and account settings."
              />
            ) : (
              <ErrorBoundary sectionName="Account Settings">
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
              </ErrorBoundary>
            )}
          </div>
        )}
      </div>

      {/* Global Search Modal (Ctrl/Cmd+K or Sidebar Search) */}
      <SearchConversationsModal
        isOpen={searchModalOpen}
        onClose={handleCloseSearchModal}
        sessions={searchSessions ?? sessions}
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
