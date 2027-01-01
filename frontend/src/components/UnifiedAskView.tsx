"use client";

import React, { useState, useRef, useEffect, useLayoutEffect, useMemo, useCallback } from "react";
import {
  X,
  PanelRight,
  ChevronDown,
  ChevronUp,
  Activity,
  ArrowDown,
  RefreshCw,
  Loader2,
  AlertCircle,
} from "@/components/icons";
import {
  ChatSession,
  CitationItem,
  GroundedSuggestionItem,
  KnowledgeMode,
  ManagedDocument,
  QueryMode,
  RetrievalStrategy,
  SuggestionMode,
  SuggestionProvenanceInput,
} from "@/lib/types";
import { PromptCapsule } from "./PromptCapsule";
import { knowledgeModeTraceLabel } from "@/lib/knowledgeMode";
import { formatInspectorPageLabel } from "@/lib/provenance";
import { DocumentPreviewModal } from "./DocumentPreviewModal";
import {
  DocumentEditorPanel,
  type EditorDraftState,
  loadEditorDraft,
} from "./DocumentEditorPanel";
import { UserMessage } from "./UserMessage";
import { AssistantMessage } from "./AssistantMessage";
import { SelectionContextPreview } from "./SelectionContextPreview";
import { TextSelectionAction } from "./TextSelectionAction";
import { DynamicGreeting as DynamicGreetingBanner } from "./DynamicGreeting";
import {
  DynamicGreeting,
  getMsUntilNextGreetingTransition,
  LAST_GREETING_COOKIE,
  markSessionGreetingAnimationCompleted,
  resolveGreetingLifecycleStep,
  subscribeGreetingHistorySync,
} from "@/lib/greetings";
import {
  EMPTY_SUGGESTION_ROTATION_COUNT,
  filterActionableFollowUps,
  getEmptyStateSuggestions,
  resolveFollowUpAction,
} from "@/lib/suggestions";
import {
  createMessageAnimationTrackerState,
  resolveAnimatedMessageIds,
} from "@/lib/motion";

interface UnifiedAskViewProps {
  isGuest: boolean;
  conversationInitialized?: boolean;
  activeSession: ChatSession;
  isConversationLoading?: boolean;
  hasOlderMessages?: boolean;
  loadingOlderMessages?: boolean;
  onLoadOlderMessages?: () => Promise<void>;
  getSavedScrollState?: (conversationId: string) => { scrollTop: number | null; isAtBottom: boolean } | null;
  onSaveScrollState?: (conversationId: string, scrollTop: number | null, isAtBottom: boolean) => void;
  greetingSessionKey: string;
  initialGreeting?: DynamicGreeting | null;
  documents: ManagedDocument[];
  onToggleDocument: (id: string) => void;
  query: string;
  onChangeQuery: (val: string) => void;
  onSubmitQuery: (
    overridePrompt?: string,
    options?: {
      selectedContext?: string;
      suggestionEvidence?: SuggestionProvenanceInput;
    }
  ) => void;
  selectedContext?: string;
  onClearSelectedContext: () => void;
  onAskAboutSelection: (selectedText: string) => void;
  onStopGeneration: () => void;
  onRetryPrompt: (prompt: string, userMessageId?: string) => void;
  onEditMessage: (messageId: string, content: string) => Promise<void>;
  isLoading: boolean;
  streamingMessageId?: string | null;
  streamingText?: string;
  onFeedback: (payload: { messageId: string; responseId: string; score: number; question: string; answer: string; reason?: string; comment?: string }) => Promise<void>;
  onOpenDocuments: () => void;
  onOpenGoogleDrive?: () => void;
  onOpenGitHub?: () => void;
  onOpenNotion?: () => void;
  onOpenWebCrawler?: () => void;
  onUploadLocalFiles: (files: FileList | File[]) => Promise<void>;
  strategy: RetrievalStrategy;
  onChangeStrategy: (s: RetrievalStrategy) => void;
  queryMode: QueryMode;
  onChangeQueryMode: (q: QueryMode) => void;
  knowledgeMode: KnowledgeMode;
  onChangeKnowledgeMode: (m: KnowledgeMode) => void;
  topK: number;
  onChangeTopK: (k: number) => void;
  userName: string;
  getGuestSessionId?: () => string;
  documentsLoading?: boolean;
  suggestionMode?: SuggestionMode;
  documentSuggestions?: string[];
  documentSuggestionItems?: GroundedSuggestionItem[];
  suggestionError?: string | null;
  onRetryDocumentSuggestions?: () => void;
}

const useIsomorphicLayoutEffect = typeof window !== "undefined" ? useLayoutEffect : useEffect;

export function UnifiedAskView({
  isGuest,
  conversationInitialized = true,
  activeSession,
  isConversationLoading = false,
  hasOlderMessages = false,
  loadingOlderMessages = false,
  onLoadOlderMessages,
  getSavedScrollState,
  onSaveScrollState,
  greetingSessionKey,
  initialGreeting = null,
  documents,
  onToggleDocument,
  query,
  onChangeQuery,
  onSubmitQuery,
  selectedContext = "",
  onClearSelectedContext,
  onAskAboutSelection,
  onStopGeneration,
  onRetryPrompt,
  onEditMessage,
  isLoading,
  streamingMessageId = null,
  streamingText = "",
  onFeedback,
  onOpenDocuments,
  onOpenGoogleDrive,
  onOpenGitHub,
  onOpenNotion,
  onOpenWebCrawler,
  onUploadLocalFiles,
  strategy,
  onChangeStrategy,
  queryMode,
  onChangeQueryMode,
  knowledgeMode,
  onChangeKnowledgeMode,
  topK,
  onChangeTopK,
  userName,
  getGuestSessionId,
  documentsLoading = false,
  suggestionMode = "empty",
  documentSuggestions = [],
  documentSuggestionItems = [],
  suggestionError = null,
  onRetryDocumentSuggestions,
}: UnifiedAskViewProps) {
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [traceExpanded, setTraceExpanded] = useState(true);
  const [selectedCitation, setSelectedCitation] = useState<CitationItem | null>(null);
  const [inspectedMessageId, setInspectedMessageId] = useState<string | null>(null);
  const [previewDoc, setPreviewDoc] = useState<ManagedDocument | null>(null);
  const [activeEditorDraft, setActiveEditorDraft] = useState<EditorDraftState | null>(null);
  const [showJumpToPresent, setShowJumpToPresent] = useState(false);

  // Three independent lifecycle states: greetingInitialized, conversationInitialized (prop), greetingAnimationCompleted
  const [emptyRotationIndex, setEmptyRotationIndex] = useState(0);
  const [greetingInitialized, setGreetingInitialized] = useState<boolean>(() =>
    Boolean(initialGreeting)
  );
  const [greetingAnimationCompleted, setGreetingAnimationCompleted] = useState<boolean>(() =>
    Boolean(initialGreeting)
  );
  const [animationRunId, setAnimationRunId] = useState<number>(0);
  const [greeting, setGreeting] = useState<DynamicGreeting | null>(() => initialGreeting ?? null);

  // Derive 4 balanced empty-state suggestions across all 3 categories locally
  // without triggering any LLM API call or creating a conversation.
  const emptySuggestions = useMemo(
    () => getEmptyStateSuggestions(emptyRotationIndex),
    [emptyRotationIndex]
  );

  const handleRotateEmptySuggestions = useCallback(() => {
    setEmptyRotationIndex((prev) => (prev + 1) % EMPTY_SUGGESTION_ROTATION_COUNT);
  }, []);

  // Auto-scroll management
  const messagesContainerRef = useRef<HTMLDivElement>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const followUpUploadInputRef = useRef<HTMLInputElement>(null);
  const clickedFollowUpsBySessionRef = useRef<Map<string, string[]>>(new Map());
  const userScrolledUpRef = useRef<boolean>(false);
  const lastScrollTopRef = useRef<number>(0);
  const isProgrammaticScrollRef = useRef<boolean>(false);
  const prevMsgCountRef = useRef<number>(0);
  const activeMsgCountRef = useRef<number>(activeSession.messages.length);
  activeMsgCountRef.current = activeSession.messages.length;
  const pendingInitialScrollSessionRef = useRef<string | null>(activeSession.id || null);
  const messageAnimTrackerRef = useRef(createMessageAnimationTrackerState());
  const animatedMessageIds = resolveAnimatedMessageIds(messageAnimTrackerRef.current, {
    sessionId: activeSession.id,
    messageIds: activeSession.messages.map((m) => m.id),
    isConversationLoading,
    isGenerating: isLoading,
  });
  const stableThreadSwitchKeyRef = useRef<{ key: string; prevId: string }>({
    key: activeSession.id || "active-draft",
    prevId: activeSession.id || "",
  });
  const incomingId = activeSession.id || "";
  if (incomingId !== stableThreadSwitchKeyRef.current.prevId) {
    const wasDraftOrEmpty =
      stableThreadSwitchKeyRef.current.prevId === "" ||
      stableThreadSwitchKeyRef.current.prevId === "draft";
    if (!(wasDraftOrEmpty && incomingId && isLoading && activeSession.messages.length > 0)) {
      stableThreadSwitchKeyRef.current.key = incomingId || "active-draft";
    }
    stableThreadSwitchKeyRef.current.prevId = incomingId;
  }
  const stableThreadSwitchKey = stableThreadSwitchKeyRef.current.key;

  const selectedFiles = documents.filter((d) => d.selected && d.status === "completed");
  const completedDocsCount = documents.filter((d) => d.status === "completed").length;
  const completedDocsCountRef = useRef<number>(completedDocsCount);
  completedDocsCountRef.current = completedDocsCount;
  const hasResearchActivityRef = useRef<boolean>(false);
  hasResearchActivityRef.current =
    completedDocsCount >= 2 || (suggestionMode === "ready" && documentSuggestions.length > 0);
  const isLanding = activeSession.messages.length === 0 && !isConversationLoading;
  useEffect(() => {
    if (!isLanding || !greetingInitialized || !greeting?.id) return;
    // Only the public library ID is needed to avoid a repeat on the next page load.
    try {
      document.cookie = `${LAST_GREETING_COOKIE}=${encodeURIComponent(greeting.id)}; Path=/; SameSite=Lax; Max-Age=2592000`;
    } catch {
      // Browsers with cookies disabled can still show the server greeting.
    }
  }, [isLanding, greetingInitialized, greeting?.id]);
  const lastShownHeadlineRef = useRef<string | null>(initialGreeting?.headline ?? null);
  const activeSessionIdRef = useRef<string>(activeSession.id);
  activeSessionIdRef.current = activeSession.id;
  const activeMsgLenRef = useRef<number>(activeSession.messages.length);
  activeMsgLenRef.current = activeSession.messages.length;
  const isConvLoadingRef = useRef<boolean>(isConversationLoading);
  isConvLoadingRef.current = isConversationLoading;

  const handleGreetingAnimationComplete = useCallback(
    (runId: number) => {
      markSessionGreetingAnimationCompleted(greetingSessionKey, runId);
      setGreetingAnimationCompleted(true);
    },
    [greetingSessionKey]
  );

  // Sync cross-tab greeting history updates cleanly without regenerating locked greetings
  useEffect(() => {
    return subscribeGreetingHistorySync(() => {});
  }, []);

  const syncGreeting = useCallback(() => {
    const result = resolveGreetingLifecycleStep({
      initialGreeting,
      greetingSessionKey,
      activeSessionId: activeSessionIdRef.current,
      hasActiveMessages: activeMsgLenRef.current > 0,
      isConversationLoading: isConvLoadingRef.current,
      uploadedDocumentCount: completedDocsCountRef.current,
      hasResearchActivity: hasResearchActivityRef.current,
      lastShownHeadline: lastShownHeadlineRef.current,
    });

    const { snapshot } = result;
    if (result.status === "returning_conversation" || result.status === "missing_session") {
      setGreetingInitialized((prev) => (prev ? false : prev));
      setGreetingAnimationCompleted((prev) => (prev ? false : prev));
      return;
    }

    if (snapshot.activeGreeting) {
      lastShownHeadlineRef.current = snapshot.activeGreeting.headline;
    }

    setGreetingInitialized((prev) =>
      prev === snapshot.greetingInitialized ? prev : snapshot.greetingInitialized
    );
    setGreetingAnimationCompleted((prev) =>
      prev === snapshot.greetingAnimationCompleted ? prev : snapshot.greetingAnimationCompleted
    );
    setAnimationRunId((prev) =>
      prev === snapshot.animationRunId ? prev : snapshot.animationRunId
    );
    setGreeting((prev) => {
      const next = snapshot.activeGreeting;
      if (!next) return null;
      return prev &&
        prev.id === next.id &&
        prev.headline === next.headline &&
        prev.subtext === next.subtext
        ? prev
        : next;
    });
  }, [greetingSessionKey, initialGreeting]);

  // Adopt the visible server greeting before paint and retain it across auth updates.
  useIsomorphicLayoutEffect(() => {
    if (!isLanding || !greetingSessionKey) return;
    let timerId: number | null = null;
    let cancelled = false;

    const refreshAndSchedule = () => {
      if (cancelled) return;
      syncGreeting();
      const waitMs = getMsUntilNextGreetingTransition(new Date());
      timerId = window.setTimeout(refreshAndSchedule, waitMs);
    };

    refreshAndSchedule();

    const handleVisibilityOrFocus = () => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
      if (timerId !== null) window.clearTimeout(timerId);
      refreshAndSchedule();
    };

    document.addEventListener("visibilitychange", handleVisibilityOrFocus);
    window.addEventListener("focus", handleVisibilityOrFocus);

    return () => {
      cancelled = true;
      if (timerId !== null) window.clearTimeout(timerId);
      document.removeEventListener("visibilitychange", handleVisibilityOrFocus);
      window.removeEventListener("focus", handleVisibilityOrFocus);
    };
  }, [isLanding, greetingSessionKey, syncGreeting]);

  useEffect(() => {
    pendingInitialScrollSessionRef.current = activeSession.id || null;
    prevMsgCountRef.current = activeMsgCountRef.current;
    userScrolledUpRef.current = false;
    lastScrollTopRef.current = 0;
    setShowJumpToPresent(false);
    setSelectedCitation(null);
    setInspectedMessageId(null);
    setInspectorOpen(false);
  }, [activeSession.id]);

  // Intelligently position scroll on conversation open (restore saved offset or instant bottom)
  // and auto-scroll while streaming if user hasn't scrolled upward.
  useEffect(() => {
    const container = messagesContainerRef.current;
    const msgCount = activeSession.messages.length;
    if (!container) return;

    if (pendingInitialScrollSessionRef.current === activeSession.id) {
      if (isConversationLoading || msgCount === 0) return;
      pendingInitialScrollSessionRef.current = null;
      prevMsgCountRef.current = msgCount;

      const saved = activeSession.id && activeSession.id !== "draft"
        ? getSavedScrollState?.(activeSession.id)
        : null;

      if (saved && !saved.isAtBottom && saved.scrollTop !== null) {
        userScrolledUpRef.current = true;
        const targetTop = saved.scrollTop;
        requestAnimationFrame(() => {
          const el = messagesContainerRef.current;
          if (!el) return;
          isProgrammaticScrollRef.current = true;
          el.scrollTop = targetTop;
          lastScrollTopRef.current = el.scrollTop;
          const dist = el.scrollHeight - el.scrollTop - el.clientHeight;
          setShowJumpToPresent(dist > 120);
          requestAnimationFrame(() => {
            isProgrammaticScrollRef.current = false;
          });
        });
      } else {
        userScrolledUpRef.current = false;
        setShowJumpToPresent(false);
        isProgrammaticScrollRef.current = true;
        container.scrollTop = container.scrollHeight;
        lastScrollTopRef.current = container.scrollTop;
        requestAnimationFrame(() => {
          isProgrammaticScrollRef.current = false;
        });
      }
      return;
    }

    const isNewMessage = msgCount > prevMsgCountRef.current;
    prevMsgCountRef.current = msgCount;

    if (userScrolledUpRef.current) return;

    isProgrammaticScrollRef.current = true;
    if (isNewMessage && !isLoading) {
      messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
    } else {
      container.scrollTop = container.scrollHeight;
    }
    lastScrollTopRef.current = container.scrollTop;

    requestAnimationFrame(() => {
      isProgrammaticScrollRef.current = false;
    });
  }, [activeSession.id, activeSession.messages, streamingText, isLoading, isConversationLoading, getSavedScrollState]);

  const handleContainerScroll = () => {
    const container = messagesContainerRef.current;
    if (!container) return;

    const { scrollTop, scrollHeight, clientHeight } = container;
    const distanceFromBottom = scrollHeight - scrollTop - clientHeight;
    setShowJumpToPresent(distanceFromBottom > 120);

    if (!isProgrammaticScrollRef.current) {
      if (scrollTop < lastScrollTopRef.current - 4 && distanceFromBottom > 60) {
        userScrolledUpRef.current = true;
      } else if (distanceFromBottom <= 60) {
        userScrolledUpRef.current = false;
      }
    }
    lastScrollTopRef.current = scrollTop;
    if (
      !isProgrammaticScrollRef.current &&
      pendingInitialScrollSessionRef.current !== activeSession.id &&
      activeSession.id &&
      activeSession.id !== "draft"
    ) {
      onSaveScrollState?.(activeSession.id, scrollTop, distanceFromBottom <= 60);
    }
  };

  const handleLoadOlderMessages = async () => {
    const container = messagesContainerRef.current;
    const convId = activeSession.id;
    const previousHeight = container?.scrollHeight || 0;
    const previousTop = container?.scrollTop || 0;
    userScrolledUpRef.current = true;
    await onLoadOlderMessages?.();
    requestAnimationFrame(() => {
      const el = messagesContainerRef.current;
      if (!el) return;
      isProgrammaticScrollRef.current = true;
      const targetTop = previousTop + (el.scrollHeight - previousHeight);
      el.scrollTop = targetTop;
      lastScrollTopRef.current = el.scrollTop;
      const dist = el.scrollHeight - el.scrollTop - el.clientHeight;
      setShowJumpToPresent(dist > 120);
      if (convId && convId !== "draft") {
        onSaveScrollState?.(convId, el.scrollTop, dist <= 60);
      }
      requestAnimationFrame(() => {
        isProgrammaticScrollRef.current = false;
      });
    });
  };

  const jumpToPresent = () => {
    userScrolledUpRef.current = false;
    setShowJumpToPresent(false);
    const container = messagesContainerRef.current;
    if (container && activeSession.id && activeSession.id !== "draft") {
      onSaveScrollState?.(activeSession.id, container.scrollHeight, true);
    }
    messagesEndRef.current?.scrollIntoView({
      behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches
        ? "auto"
        : "smooth",
      block: "end",
    });
  };

  const lastAssistantWithMeta = useMemo(() => {
    for (let i = activeSession.messages.length - 1; i >= 0; i -= 1) {
      const m = activeSession.messages[i];
      if (m.role === "assistant" && m.responseMeta) return m;
    }
    return undefined;
  }, [activeSession.messages]);

  const inspectedAssistantWithMeta = useMemo(() => {
    if (inspectedMessageId) {
      const found = activeSession.messages.find(
        (m) => m.id === inspectedMessageId && m.role === "assistant" && m.responseMeta
      );
      if (found) return found;
    }
    return lastAssistantWithMeta;
  }, [activeSession.messages, inspectedMessageId, lastAssistantWithMeta]);

  const activeMeta = inspectedAssistantWithMeta?.responseMeta;
  const activeCitation: CitationItem | null =
    selectedCitation || activeMeta?.citations?.[0] || null;
  const activeTrace = activeMeta?.execution_trace || [];

  const handleCitationClick = useCallback((cit: CitationItem, msgId?: string) => {
    if (msgId) setInspectedMessageId(msgId);
    setSelectedCitation(cit);
    setInspectorOpen(true);
  }, []);

  const handleOpenSourcesPanel = useCallback((msgId?: string) => {
    if (msgId) {
      setInspectedMessageId(msgId);
      setSelectedCitation(null);
    }
    setInspectorOpen(true);
  }, []);

  const handleOpenTracePanel = useCallback((msgId?: string) => {
    if (msgId) {
      setInspectedMessageId(msgId);
      setSelectedCitation(null);
    }
    setInspectorOpen(true);
    setTraceExpanded(true);
  }, []);

  const handleUserSubmit = useCallback(
    (override?: string, suggestionEvidence?: SuggestionProvenanceInput) => {
      userScrolledUpRef.current = false;
      const submitOptions =
        selectedContext || suggestionEvidence
          ? {
              ...(selectedContext ? { selectedContext } : {}),
              ...(suggestionEvidence ? { suggestionEvidence } : {}),
            }
          : undefined;
      onSubmitQuery(override, submitOptions);
    },
    [onSubmitQuery, selectedContext]
  );

  const handleFollowUpClick = useCallback(
    (label: string) => {
      const sessionKey = activeSession.id || "draft";
      const existingClicked = clickedFollowUpsBySessionRef.current.get(sessionKey) || [];
      if (!existingClicked.includes(label)) {
        clickedFollowUpsBySessionRef.current.set(sessionKey, [...existingClicked, label]);
      }

      const activeDocs = documents.filter((d) => d.selected && d.status === "completed");
      const readyDocs = activeDocs.length > 0 ? activeDocs : documents.filter((d) => d.status === "completed");
      const action = resolveFollowUpAction(label, {
        hasDocuments: readyDocs.length > 0,
        documentCount: readyDocs.length,
        documentNames: readyDocs.map((d) => d.filename).filter(Boolean),
      });

      if (action.kind === "upload") {
        followUpUploadInputRef.current?.click();
        return;
      }
      if (action.kind === "connect_drive" || action.kind === "explore_workspace") {
        onOpenDocuments();
        return;
      }
      handleUserSubmit(action.prompt);
    },
    [activeSession.id, documents, handleUserSubmit, onOpenDocuments]
  );

  const handleOpenDocumentEditor = useCallback(
    (payload: {
      messageId: string;
      title: string;
      recipient?: string;
      subject?: string;
      content: string;
      contentType: import("@/lib/types").ResponseContentType;
    }) => {
      setInspectorOpen(false);
      const saved = loadEditorDraft(payload.messageId);
      if (saved) {
        setActiveEditorDraft(saved);
        return;
      }
      setActiveEditorDraft({
        messageId: payload.messageId,
        title: payload.title,
        recipient: payload.recipient,
        originalRecipient: payload.recipient,
        subject: payload.subject,
        originalSubject: payload.subject,
        content: payload.content,
        originalContent: payload.content,
        contentType: payload.contentType,
        updatedAt: Date.now(),
      });
    },
    []
  );

  const handleRegenerateClick = useCallback(
    (userMessageId: string, prompt: string) => {
      userScrolledUpRef.current = false;
      setSelectedCitation(null);
      setInspectedMessageId(null);
      setInspectorOpen(false);
      onRetryPrompt(prompt, userMessageId);
    },
    [onRetryPrompt]
  );

  const inspectorContent = (
    <div className="flex flex-col justify-between h-full gap-5 min-w-0">
      <div className="space-y-4 min-w-0">
        <div className="flex items-center justify-between gap-2 min-w-0">
          <h2 className="font-sans text-base font-semibold tracking-[-0.015em] text-ink m-0">
            Source Inspector
          </h2>
          <button
            type="button"
            aria-label="Close Source Inspector"
            onClick={() => setInspectorOpen(false)}
            className="w-8 h-8 rounded-lg hover:bg-[var(--surface-hover)] flex items-center justify-center text-muted hover:text-ink cursor-pointer shrink-0"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {activeCitation ? (
          <div className="paper-card rounded-xl p-4 space-y-3 min-w-0 overflow-hidden">
            <div className="flex items-center justify-between gap-2 text-xs min-w-0">
              <span className="font-mono px-2 py-0.5 rounded bg-obsidian text-alabaster text-[11px] font-medium shrink-0">
                Source [{activeCitation.citation_index}]
              </span>
              <span className="text-muted font-mono shrink-0 tabular-nums">
                {formatInspectorPageLabel(activeCitation.page_number)}
              </span>
            </div>
            <div
              className="text-xs font-semibold text-ink break-words [overflow-wrap:anywhere] leading-snug"
              title={activeCitation.filename}
            >
              {activeCitation.filename}
            </div>
            <blockquote className="text-[13px] leading-relaxed text-ink/90 bg-alabaster/70 p-3.5 rounded-lg border-l-[3px] border-obsidian m-0 font-sans whitespace-pre-wrap break-words [overflow-wrap:anywhere]">
              &ldquo;{activeCitation.quote_snippet}&rdquo;
            </blockquote>
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-muted pt-1 min-w-0">
              <span className="tabular-nums">Score: {activeCitation.score.toFixed(3)}</span>
              <span className="break-words [overflow-wrap:anywhere]">
                {activeCitation.retrieval_method || strategy}
              </span>
            </div>
          </div>
        ) : (
          <div className="paper-card rounded-xl p-4 text-xs text-secondary leading-relaxed">
            Click any inline citation badge <span className="citation-pill">1</span> inside an AI answer to inspect its page reference, retrieval score, and exact passage excerpt.
          </div>
        )}
      </div>

      {/* Collapsible Real LangGraph DAG Execution Trace */}
      <div className="p-4 rounded-xl bg-alabaster/60 border border-[var(--border-subtle)] space-y-2.5 min-w-0 overflow-hidden">
        <button
          type="button"
          onClick={() => setTraceExpanded((p) => !p)}
          className="w-full flex items-center justify-between gap-2 text-left cursor-pointer min-w-0"
        >
          <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-muted min-w-0 truncate">
            <Activity className="w-3.5 h-3.5 shrink-0" />
            <span className="truncate">LangGraph DAG Trace</span>
          </span>
          {traceExpanded ? (
            <ChevronUp className="w-3.5 h-3.5 text-muted shrink-0" />
          ) : (
            <ChevronDown className="w-3.5 h-3.5 text-muted shrink-0" />
          )}
        </button>

        {traceExpanded && (
          <div className="space-y-2.5 text-[11px] min-w-0">
            {activeMeta ? (
              <>
                <div className="grid grid-cols-2 gap-x-2.5 gap-y-1.5 font-mono text-muted min-w-0">
                  <div className="min-w-0 break-words [overflow-wrap:anywhere]">
                    Status:{" "}
                    <span className="text-ink font-semibold">
                      {activeMeta.guardrails?.unsupported_question
                        ? "Unsupported"
                        : activeMeta.response_type === "partially_grounded" ||
                          activeMeta.provenance?.grounding_status === "partial"
                        ? "Partially Supported"
                        : "Completed"}
                    </span>
                  </div>
                  <div className="min-w-0 break-words [overflow-wrap:anywhere] text-right tabular-nums">
                    Latency:{" "}
                    <span className="text-ink font-semibold">
                      {activeMeta.execution_time_ms.toFixed(0)}ms
                    </span>
                  </div>
                  <div className="min-w-0 break-words [overflow-wrap:anywhere]">
                    Strategy: <span className="text-ink">{activeMeta.strategy_used}</span>
                  </div>
                  <div className="min-w-0 break-words [overflow-wrap:anywhere] text-right">
                    Query Mode: <span className="text-ink">{activeMeta.query_mode_used}</span>
                  </div>
                  <div className="min-w-0 break-words [overflow-wrap:anywhere]">
                    Knowledge:{" "}
                    <span className="text-ink font-semibold" data-knowledge-mode-trace={knowledgeModeTraceLabel(activeMeta.knowledge_mode_used || activeMeta.provenance?.knowledge_mode)}>
                      {knowledgeModeTraceLabel(activeMeta.knowledge_mode_used || activeMeta.provenance?.knowledge_mode)}
                    </span>
                  </div>
                  <div className="min-w-0 break-words [overflow-wrap:anywhere] text-right">
                    Route: <span className="text-ink">{activeMeta.conversation_mode || "rag"}</span>
                  </div>
                  {activeMeta.guardrails && (
                    <>
                      <div className="min-w-0 break-words [overflow-wrap:anywhere]">
                        Grounding:{" "}
                        <span className="text-ink font-semibold">
                          {activeMeta.guardrails.is_grounded
                            ? "Grounded"
                            : activeMeta.response_type === "partially_grounded" ||
                              activeMeta.provenance?.grounding_status === "partial"
                            ? "Partial"
                            : "Unverified"}
                        </span>
                      </div>
                      <div className="min-w-0 break-words [overflow-wrap:anywhere] text-right">
                        Risk:{" "}
                        <span className="text-ink">{activeMeta.guardrails.hallucination_risk}</span>
                      </div>
                    </>
                  )}
                </div>

                {activeTrace.length > 0 && (
                  <div className="pt-2 border-t border-[var(--border-subtle)] space-y-1 font-mono text-[10.5px] min-w-0">
                    {activeTrace.map((node, i) => (
                      <div
                        key={i}
                        className="flex items-start gap-1.5 text-muted min-w-0"
                        title={node}
                      >
                        <span className="text-emerald-500 shrink-0">&bull;</span>
                        <span className="min-w-0 flex-1 break-words [overflow-wrap:anywhere] leading-snug">
                          {node}
                        </span>
                      </div>
                    ))}
                  </div>
                )}

                {activeMeta.guardrails?.warnings && activeMeta.guardrails.warnings.length > 0 && (
                  <div className="p-2 rounded-lg bg-amber-500/10 text-amber-500 font-mono break-words [overflow-wrap:anywhere]">
                    {activeMeta.guardrails.warnings.join(" · ")}
                  </div>
                )}
              </>
            ) : (
              <div className="font-mono text-muted leading-relaxed">
                Pipeline telemetry populates automatically once a query executes.
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );

  return (
    <div className="flex-1 min-h-0 flex relative overflow-hidden">
      {!isLanding && <TextSelectionAction onAsk={onAskAboutSelection} />}
      {/* MAIN CHAT COLUMN */}
      <div className="flex-1 min-w-0 min-h-0 flex flex-col">
        {isLanding ? (
          /* NEW CHAT LANDING SCREEN — Centered with safe top clearance via my-auto */
          <main
            className="flex-1 min-h-0 overflow-y-auto overscroll-contain flex flex-col items-center justify-start px-3.5 sm:px-6 pt-3 sm:pt-6 pb-[max(0.75rem,env(safe-area-inset-bottom))] sm:pb-12"
            data-conversation-initialized={conversationInitialized ? "true" : "false"}
          >
            <div className="w-full max-w-[720px] my-auto flex flex-col items-center">
            <DynamicGreetingBanner
              greeting={greeting}
              greetingInitialized={greetingInitialized}
              greetingAnimationCompleted={greetingAnimationCompleted}
              animationRunId={animationRunId}
              onAnimationComplete={handleGreetingAnimationComplete}
            />

            {selectedContext && (
              <div className="w-full max-w-[720px] px-1">
                <SelectionContextPreview
                  text={selectedContext}
                  onClear={onClearSelectedContext}
                />
              </div>
            )}

            <div className="ragvion-prompt-aura w-full max-w-[720px] flex justify-center">
              <PromptCapsule
                documentsLoading={documentsLoading}
                query={query}
                onChangeQuery={onChangeQuery}
                onSubmit={() => handleUserSubmit()}
                onStop={onStopGeneration}
                isLoading={isLoading}
                selectedFiles={selectedFiles}
                onOpenVault={onOpenDocuments}
                onOpenGoogleDrive={onOpenGoogleDrive || onOpenDocuments}
                onOpenGitHub={onOpenGitHub || onOpenDocuments}
                onOpenNotion={onOpenNotion || onOpenDocuments}
                onOpenWebCrawler={onOpenWebCrawler || onOpenDocuments}
                onUploadLocalFiles={onUploadLocalFiles}
                onToggleFile={onToggleDocument}
                onSelectDocument={(doc) => setPreviewDoc(doc)}
                strategy={strategy}
                onChangeStrategy={onChangeStrategy}
                queryMode={queryMode}
                onChangeQueryMode={onChangeQueryMode}
                knowledgeMode={knowledgeMode}
                onChangeKnowledgeMode={onChangeKnowledgeMode}
                topK={topK}
                onChangeTopK={onChangeTopK}
                placeholder={selectedContext ? "Ask anything about this selection..." : undefined}
              />
            </div>

            {/* Hybrid Context-Aware Suggestions */}
            <section
              aria-label="Suggested prompts"
              data-suggestion-state={suggestionMode}
              className="mt-3 sm:mt-5 w-full max-w-[720px] transition-opacity duration-200"
            >
              {suggestionMode === "processing" ? (
                <div className="space-y-2" role="status" aria-live="polite">
                  <div className="flex items-center justify-between px-1">
                    <span className="inline-flex items-center gap-2 text-[11px] font-medium text-muted">
                      <Loader2 className="w-3.5 h-3.5 animate-spin text-secondary" />
                      <span>
                        {selectedFiles.length === 0
                          ? "Indexing documents — preparing grounded suggestions…"
                          : "Updating document suggestions…"}
                      </span>
                    </span>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    {[0, 1, 2, 3].map((slot) => (
                      <div
                        key={slot}
                        className={`h-[50px] sm:h-[54px] rounded-xl border border-[var(--border-subtle)]/80 px-3.5 py-2 sm:py-2.5 flex-col justify-center gap-1.5 ragvion-skeleton ${
                          slot >= 2 ? "hidden sm:flex" : "flex"
                        }`}
                      >
                        <div className="h-2.5 w-24 rounded bg-black/[0.04] dark:bg-white/[0.06]" />
                        <div className="h-3 w-4/5 rounded bg-black/[0.04] dark:bg-white/[0.06]" />
                      </div>
                    ))}
                  </div>
                </div>
              ) : (suggestionMode === "ready" || suggestionMode === "error") && documentSuggestions.length > 0 ? (
                <div className="space-y-2">
                  {suggestionMode === "error" ? (
                    <div className="flex items-center justify-between gap-2 px-1">
                      <span className="inline-flex items-center gap-1.5 text-[11px] text-muted min-w-0">
                        <AlertCircle className="w-3.5 h-3.5 shrink-0 text-amber-400/80" />
                        <span className="truncate">
                          {suggestionError || "Live document suggestions unavailable — showing fallback prompts."}
                        </span>
                      </span>
                      {onRetryDocumentSuggestions && (
                        <button
                          type="button"
                          onClick={onRetryDocumentSuggestions}
                          className="shrink-0 h-6 px-2 rounded-md border border-[var(--border-subtle)] text-[11px] font-medium text-secondary hover:text-ink hover:bg-[var(--surface-hover)] transition cursor-pointer inline-flex items-center gap-1"
                        >
                          <RefreshCw className="w-3 h-3" />
                          <span>Retry</span>
                        </button>
                      )}
                    </div>
                  ) : (
                    <div className="flex items-center justify-between px-1">
                      <span className="text-[11px] font-medium text-muted">
                        Suggested from {selectedFiles.length} active{" "}
                        {selectedFiles.length === 1 ? "document" : "documents"}
                      </span>
                      {onRetryDocumentSuggestions && (
                        <button
                          type="button"
                          onClick={onRetryDocumentSuggestions}
                          title="Generate new document questions"
                          aria-label="Refresh document suggestions"
                          className="h-6 w-6 rounded-md inline-flex items-center justify-center text-muted hover:text-ink hover:bg-[var(--surface-hover)] transition cursor-pointer"
                        >
                          <RefreshCw className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  )}
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 sm:gap-2.5">
                    {documentSuggestions.slice(0, 5).map((chip, idx) => {
                      const matchedItem =
                        documentSuggestionItems[idx]?.question === chip
                          ? documentSuggestionItems[idx]
                          : documentSuggestionItems.find((item) => item.question === chip);
                      const provenance: SuggestionProvenanceInput | undefined = matchedItem
                        ? {
                            document_ids: matchedItem.document_ids,
                            chunk_ids: matchedItem.chunk_ids,
                            components: matchedItem.components,
                          }
                        : undefined;
                      return (
                        <button
                          key={`${suggestionMode}-doc-${idx}-${chip.slice(0, 24)}`}
                          type="button"
                          onClick={() => handleUserSubmit(chip, provenance)}
                          className={`ragvion-card-interactive ragvion-section-reveal group w-full rounded-xl bg-paper/75 dark:bg-white/[0.03] hover:bg-[var(--surface-hover)]/85 dark:hover:bg-white/[0.06] backdrop-blur-[2px] border border-[var(--border-subtle)] hover:border-[var(--accent-border)] px-3.5 py-2.5 sm:px-4 sm:py-3 text-left transition-[border-color,background-color,transform] duration-200 cursor-pointer select-none ${
                            idx >= 2 ? "hidden sm:block" : ""
                          }`}
                        >
                          <span className="block text-[12.5px] leading-snug text-ink/80 group-hover:text-ink line-clamp-2">
                            {chip}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              ) : (
                <div className="space-y-2">
                  <div className="flex items-center justify-between px-1">
                    <span className="text-[11px] font-medium text-muted">
                      Explore Ragvion &amp; RAG
                    </span>
                    <button
                      type="button"
                      onClick={
                        selectedFiles.length > 0 && onRetryDocumentSuggestions
                          ? onRetryDocumentSuggestions
                          : handleRotateEmptySuggestions
                      }
                      title={
                        selectedFiles.length > 0
                          ? "Generate suggestions from active documents"
                          : "Discover another set of suggestions"
                      }
                      aria-label="Refresh suggestions"
                      className="ragvion-btn h-6 w-6 rounded-md inline-flex items-center justify-center text-muted hover:text-ink hover:bg-[var(--surface-hover)] cursor-pointer"
                    >
                      <RefreshCw className="w-3.5 h-3.5" />
                    </button>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 sm:gap-2.5">
                    {emptySuggestions.map((item, idx) => (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => handleUserSubmit(item.text)}
                        className={`ragvion-card-interactive ragvion-section-reveal group w-full rounded-xl bg-paper/75 dark:bg-white/[0.03] hover:bg-[var(--surface-hover)]/85 dark:hover:bg-white/[0.06] backdrop-blur-[2px] border border-[var(--border-subtle)] hover:border-[var(--accent-border)] px-3.5 py-2.5 sm:px-4 sm:py-3 text-left transition-[border-color,background-color,transform] duration-200 cursor-pointer select-none ${
                          idx >= 2 ? "hidden sm:block" : ""
                        }`}
                      >
                        <span className="block text-[10.5px] font-medium text-muted group-hover:text-secondary mb-0.5 sm:mb-1 truncate tracking-[0.01em] transition-colors">
                          {item.categoryLabel}
                        </span>
                        <span className="block text-[12.5px] leading-snug text-ink/85 group-hover:text-ink line-clamp-2 transition-colors">
                          {item.text}
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </section>
            </div>
          </main>
        ) : (
          /* ACTIVE CONVERSATION — Minimal header + Independent scrolling thread + Stationary composer */
          <div className="flex-1 min-h-0 flex flex-col relative">
            {/* Minimal Conversation Header */}
            <div className="flex md:hidden shrink-0 h-12 px-3.5 items-center justify-end gap-3 border-b border-[var(--border-subtle)]/60">
              <button
                type="button"
                onClick={() => setInspectorOpen((p) => !p)}
                className={`h-8 px-2.5 rounded-lg border text-xs font-medium inline-flex items-center gap-1.5 transition cursor-pointer shrink-0 ${
                  inspectorOpen
                    ? "bg-[var(--surface-stone)] text-ink border-ink/25"
                    : "bg-transparent border-[var(--border-subtle)] text-secondary hover:text-ink hover:bg-[var(--surface-hover)]"
                }`}
              >
                <PanelRight className="w-3.5 h-3.5" />
                <span>Sources &amp; Trace</span>
              </button>
            </div>

            {/* Region B: Independent Scrollable Conversation Thread */}
            <div className="relative flex-1 min-h-0">
              <div
                ref={messagesContainerRef}
                data-thread-scroll="true"
                onScroll={handleContainerScroll}
                className="h-full overflow-y-auto overscroll-contain px-2.5 sm:px-6 md:px-8 pt-4 sm:pt-5 pb-14 md:pb-8"
              >
                <div
                  key={stableThreadSwitchKey}
                  className="max-w-[760px] w-full min-w-0 mx-auto space-y-6 ragvion-thread-enter"
                >
                {isConversationLoading && activeSession.messages.length === 0 && (
                  <div className="min-h-48 flex items-center justify-center gap-2 text-sm text-muted" role="status">
                    <span className="h-4 w-4 rounded-full border-2 border-current border-t-transparent animate-spin" />
                    <span>Loading conversation…</span>
                  </div>
                )}
                {hasOlderMessages && onLoadOlderMessages && (
                  <div className="flex justify-center">
                    <button
                      type="button"
                      onClick={() => void handleLoadOlderMessages()}
                      disabled={loadingOlderMessages}
                      className="px-3 py-1.5 rounded-lg text-xs text-secondary hover:text-ink hover:bg-[var(--surface-hover)] disabled:opacity-50 cursor-pointer"
                    >
                      {loadingOlderMessages ? "Loading earlier messages…" : "Load earlier messages"}
                    </button>
                  </div>
                )}
                {activeSession.messages.map((msg, idx) => {
                  const isCurrentStreaming = streamingMessageId
                    ? msg.id === streamingMessageId
                    : isLoading && idx === activeSession.messages.length - 1;
                  if (msg.role === "user") {
                    return (
                      <div key={msg.id} className={animatedMessageIds.has(msg.id) ? "ragvion-msg-enter" : undefined}>
                        <UserMessage
                          id={msg.id}
                          content={msg.content}
                          selectedContext={msg.selectedContext}
                          createdAt={msg.createdAt}
                          isLoading={isLoading}
                          onRetry={() => {
                            userScrolledUpRef.current = false;
                            setSelectedCitation(null);
                            setInspectorOpen(false);
                            onRetryPrompt(msg.content, msg.id);
                          }}
                          onEdit={async (messageId, content) => {
                            setSelectedCitation(null);
                            setInspectedMessageId(null);
                            setInspectorOpen(false);
                            await onEditMessage(messageId, content);
                          }}
                        />
                      </div>
                    );
                  }

                  const effectiveMsg =
                    isCurrentStreaming && streamingText && msg.content !== streamingText
                      ? { ...msg, content: streamingText }
                      : msg;

                  const isLatestMessage = idx === activeSession.messages.length - 1;
                  const readyDocCount = documents.filter((d) => d.status === "completed").length;
                  const priorUserMessages = isLatestMessage
                    ? activeSession.messages
                        .filter((m) => m.role === "user")
                        .map((m) => m.content)
                    : [];
                  const completedActions = isLatestMessage
                    ? clickedFollowUpsBySessionRef.current.get(activeSession.id || "draft") || []
                    : [];
                  const filteredFollowUps =
                    isLatestMessage && !isCurrentStreaming
                      ? filterActionableFollowUps(effectiveMsg.responseMeta?.suggested_follow_ups, {
                          priorUserMessages,
                          completedActions,
                          isGuest,
                          hasDocuments: readyDocCount > 0,
                          maxItems: 3,
                        })
                      : [];

                  return (
                    <div key={msg.id} className={animatedMessageIds.has(msg.id) ? "ragvion-msg-enter" : undefined}>
                      <AssistantMessage
                        message={effectiveMsg}
                        isStreaming={isCurrentStreaming}
                        previousUserPrompt={activeSession.messages[idx - 1]?.content || ""}
                        previousUserMessageId={activeSession.messages[idx - 1]?.id}
                        onRegenerateResponse={handleRegenerateClick}
                        onFeedback={onFeedback}
                        onCitationClick={(cit) => handleCitationClick(cit, msg.id)}
                        onOpenSources={() => handleOpenSourcesPanel(msg.id)}
                        onOpenTrace={() => handleOpenTracePanel(msg.id)}
                        onFollowUpClick={handleFollowUpClick}
                        onOpenEditor={handleOpenDocumentEditor}
                        followUpsOverride={filteredFollowUps}
                        showFollowUps={isLatestMessage && !isCurrentStreaming}
                        activeCitationIndex={
                          inspectedAssistantWithMeta?.id === msg.id
                            ? (selectedCitation?.citation_index ?? null)
                            : null
                        }
                        isGuest={isGuest}
                      />
                    </div>
                  );
                })}
                  <div ref={messagesEndRef} className="h-2" />
                </div>
              </div>
              <input
                ref={followUpUploadInputRef}
                type="file"
                multiple
                accept=".pdf,.docx,.txt,.md,.markdown,.csv,.xlsx"
                className="sr-only"
                tabIndex={-1}
                aria-hidden="true"
                onChange={(e) => {
                  const files = e.target.files;
                  if (files && files.length > 0) {
                    void onUploadLocalFiles(files);
                  }
                  e.target.value = "";
                }}
              />
              {showJumpToPresent && (
                <div
                  data-scroll-to-bottom-wrapper="mobile"
                  className="pointer-events-none absolute inset-x-0 bottom-3 z-10 flex justify-center md:hidden"
                >
                  <button
                    type="button"
                    onClick={jumpToPresent}
                    className="ragvion-btn ragvion-popover-enter pointer-events-auto inline-flex h-9 w-9 items-center justify-center rounded-full border border-black/15 dark:border-white/20 bg-paper/95 text-ink shadow-lg backdrop-blur-md hover:bg-[var(--surface-hover)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ink/40 cursor-pointer"
                    aria-label="Jump to present"
                    title="Jump to present"
                  >
                    <ArrowDown className="h-4 w-4" aria-hidden="true" />
                  </button>
                </div>
              )}
            </div>

            {/* Region C: Stationary Bottom Message Composer */}
            <div className="shrink-0 relative z-20 px-2.5 sm:px-6 md:px-8 pt-2 sm:pt-3 pb-[max(0.625rem,env(safe-area-inset-bottom))] border-t border-[var(--border-subtle)] bg-alabaster/95 backdrop-blur-sm md:border-t-0 md:bg-gradient-to-t md:from-alabaster md:via-alabaster/95 md:to-transparent md:backdrop-blur-none">
              <div className="max-w-[760px] w-full mx-auto">
                {selectedContext && (
                  <SelectionContextPreview
                    text={selectedContext}
                    onClear={onClearSelectedContext}
                  />
                )}
                {showJumpToPresent && (
                  <div className="mb-2 hidden justify-center md:flex">
                    <button
                      type="button"
                      onClick={jumpToPresent}
                      className="ragvion-btn ragvion-popover-enter inline-flex h-8 items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-alabaster px-3 text-xs font-medium text-ink shadow-sm hover:bg-[var(--surface-hover)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ink/40 cursor-pointer"
                      aria-label="Jump to present"
                    >
                      <ArrowDown className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Jump to present</span>
                    </button>
                  </div>
                )}
                <PromptCapsule
                  documentsLoading={documentsLoading}
                  query={query}
                  onChangeQuery={onChangeQuery}
                  onSubmit={() => handleUserSubmit()}
                  onStop={onStopGeneration}
                  isLoading={isLoading}
                  selectedFiles={selectedFiles}
                  onOpenVault={onOpenDocuments}
                  onOpenGoogleDrive={onOpenGoogleDrive || onOpenDocuments}
                  onOpenGitHub={onOpenGitHub || onOpenDocuments}
                  onOpenNotion={onOpenNotion || onOpenDocuments}
                  onOpenWebCrawler={onOpenWebCrawler || onOpenDocuments}
                  onUploadLocalFiles={onUploadLocalFiles}
                  onToggleFile={onToggleDocument}
                  onSelectDocument={(doc) => setPreviewDoc(doc)}
                  strategy={strategy}
                  onChangeStrategy={onChangeStrategy}
                  queryMode={queryMode}
                  onChangeQueryMode={onChangeQueryMode}
                  knowledgeMode={knowledgeMode}
                  onChangeKnowledgeMode={onChangeKnowledgeMode}
                  topK={topK}
                  onChangeTopK={onChangeTopK}
                  placeholder={selectedContext ? "Ask anything about this selection..." : undefined}
                  compact
                />
              </div>
            </div>
          </div>
        )}
      </div>

      {/* DESKTOP COLLAPSIBLE RIGHT SOURCE INSPECTOR & TRACE PANEL */}
      {inspectorOpen && !activeEditorDraft && (
        <aside className="ragvion-panel-enter hidden lg:flex w-[330px] shrink-0 min-h-0 min-w-0 border-l border-[var(--border-subtle)] bg-sidebar/70 p-5 flex-col overflow-x-hidden overflow-y-auto">
          {inspectorContent}
        </aside>
      )}

      {/* OPEN EDITOR WORKSPACE (Desktop docked panel / Mobile full-screen view) */}
      {activeEditorDraft && (
        <DocumentEditorPanel
          draft={activeEditorDraft}
          isGuest={isGuest}
          onChangeDraft={(next) => setActiveEditorDraft(next)}
          onClose={() => setActiveEditorDraft(null)}
        />
      )}

      {/* MOBILE BOTTOM SHEET FOR SOURCE INSPECTOR & TRACE */}
      {inspectorOpen && (
        <div className="ragvion-backdrop-enter fixed inset-x-0 bottom-0 z-50 lg:hidden p-3 sm:p-4 bg-black/50">
          <div className="ragvion-sheet-enter paper-card rounded-2xl p-4 sm:p-5 max-h-[82vh] overflow-y-auto overflow-x-hidden shadow-2xl min-w-0">
            {inspectorContent}
          </div>
        </div>
      )}

      {/* ATTACHED DOCUMENT PREVIEW MODAL */}
      <DocumentPreviewModal
        document={previewDoc}
        onClose={() => setPreviewDoc(null)}
        isGuest={isGuest}
        guestSessionId={previewDoc && isGuest && getGuestSessionId ? getGuestSessionId() : undefined}
      />
    </div>
  );
}
