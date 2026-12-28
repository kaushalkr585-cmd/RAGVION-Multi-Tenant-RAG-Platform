"use client";

import React, { useRef, useState } from "react";
import {
  AlertTriangle,
  Copy,
  Check,
  ExternalLink,
  RotateCcw,
  ThumbsUp,
  ThumbsDown,
  FileText,
  Activity,
} from "@/components/icons";
import { ChatMessage, CitationItem, GenerationConfig, ResponseContentType } from "@/lib/types";
import { formatMessageTimestamp } from "@/lib/formatMessageTimestamp";
import {
  classifyResponseContent,
  deriveEditorTitle,
  isEditorEligible,
} from "@/lib/markdownResponse";
import {
  FALLBACK_EXPLANATION_TEXT,
  getResponseTypeBadgeInfo,
  HYBRID_EXPLANATION_TEXT,
  isPostRetrievalGeneralFallback as checkIsGeneralFallback,
  resolveResponseAnswerSource,
  resolveResponseType,
} from "@/lib/provenance";
import { MarkdownRenderer } from "./MarkdownRenderer";
import { RagvionLogo } from "./shared/RagvionLogo";
import { ThinkingIndicator } from "./ThinkingIndicator";
import { FeedbackPopover } from "./FeedbackPopover";

interface AssistantMessageProps {
  message: ChatMessage;
  isStreaming?: boolean;
  isBusy?: boolean;
  previousUserPrompt?: string;
  previousUserMessageId?: string;
  onRegenerateResponse?: (userMessageId: string, prompt: string, config: GenerationConfig | undefined, assistantMessageId: string) => void;
  onFeedback?: (payload: { messageId: string; responseId: string; score: number; question: string; answer: string; reason?: string; comment?: string }) => Promise<void>;
  onCitationClick?: (cit: CitationItem) => void;
  onOpenSources?: () => void;
  onOpenTrace?: () => void;
  onFollowUpClick?: (prompt: string) => void;
  onOpenEditor?: (payload: {
    messageId: string;
    title: string;
    recipient?: string;
    subject?: string;
    content: string;
    contentType: ResponseContentType;
  }) => void;
  followUpsOverride?: string[];
  showFollowUps?: boolean;
  activeCitationIndex?: number | null;
  isGuest?: boolean;
}

export const AssistantMessage = React.memo(
  function AssistantMessage({
    message,
    isStreaming = false,
    isBusy = false,
    previousUserPrompt = "",
    previousUserMessageId,
    onRegenerateResponse,
    onFeedback,
    onCitationClick,
    onOpenSources,
    onOpenTrace,
    onFollowUpClick,
    onOpenEditor,
    followUpsOverride,
    showFollowUps = true,
    activeCitationIndex,
    isGuest = false,
  }: AssistantMessageProps) {
  const [copied, setCopied] = useState(false);
  const [feedbackOpen, setFeedbackOpen] = useState(false);
  const [feedbackReason, setFeedbackReason] = useState("");
  const [feedbackComment, setFeedbackComment] = useState("");
  const [feedbackSubmitting, setFeedbackSubmitting] = useState(false);
  const [feedbackError, setFeedbackError] = useState("");
  const [feedbackSubmitted, setFeedbackSubmitted] = useState(false);
  const dislikeButtonRef = useRef<HTMLButtonElement>(null);

  const meta = message.responseMeta;
  const citations = meta?.citations || [];
  const followUps = showFollowUps ? (followUpsOverride ?? meta?.suggested_follow_ups ?? []) : [];
  const contentType = classifyResponseContent(message.content, meta?.response_format);
  const canOpenInEditor =
    !isStreaming &&
    Boolean(onOpenEditor) &&
    isEditorEligible(message.content, contentType);
  const traceId = meta?.trace_id;
  const provenance = meta?.provenance || meta?.guardrails?.provenance || null;

  const resolvedAnswerSource = resolveResponseAnswerSource(meta);
  const resolvedResponseType = resolveResponseType(meta);
  const activeBadge = getResponseTypeBadgeInfo(resolvedResponseType);
  const isPostRetrievalGeneralFallback = checkIsGeneralFallback(meta);
  const checkedDocNames = (provenance?.retrieved_document_references || [])
    .map((ref) => ref.filename)
    .filter(Boolean);

  const formatDuration = (ms: number) => {
    if (ms >= 1000) return `${(ms / 1000).toFixed(1)}s`;
    return `${ms.toFixed(0)}ms`;
  };

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Fallback
    }
  };

  const submitFeedback = async (score: number, reason?: string, comment?: string) => {
    if (!onFeedback || !traceId || feedbackSubmitting) return;
    setFeedbackSubmitting(true);
    setFeedbackError("");
    try {
      await onFeedback({
        messageId: message.id,
        responseId: traceId,
        score,
        question: previousUserPrompt,
        answer: message.content,
        reason,
        comment,
      });
      setFeedbackSubmitted(true);
      setFeedbackOpen(false);
    } catch (error) {
      setFeedbackError(error instanceof Error ? error.message : "Feedback could not be submitted. Please try again.");
    } finally {
      setFeedbackSubmitting(false);
    }
  };

  // If message failed with an error (preserve any partial streamed content above the error banner)
  if (message.errorMessage) {
    return (
      <div className="my-5 group w-full space-y-3">
        {message.content && (
          <div className="text-ink" data-ask-selection-scope="chat-message">
            <MarkdownRenderer
              content={message.content}
              responseFormat={meta?.response_format}
              citations={citations}
              onCitationClick={onCitationClick}
              activeCitationIndex={activeCitationIndex}
            />
          </div>
        )}
        <div className="rounded-2xl p-4 border border-red-500/25 bg-red-500/[0.04] space-y-2.5 max-w-3xl ragvion-banner-enter">
          <div className="flex items-center gap-2 text-xs font-semibold text-red-600 dark:text-red-400">
            <AlertTriangle className="w-4 h-4" />
            <span>Generation Interrupted</span>
          </div>
          <p className="text-[14px] text-ink m-0 leading-relaxed">{message.errorMessage}</p>
        </div>
        <div className="flex items-center justify-between gap-3 text-xs transition-opacity duration-150 opacity-100 sm:opacity-0 sm:group-hover:opacity-100 focus-within:opacity-100">
          <time dateTime={message.createdAt} className="font-mono text-[10.5px] text-muted/75">
            {formatMessageTimestamp(message.createdAt)}
          </time>
          <div className="ml-auto flex items-center gap-0.5">
            {message.content && (
              <button
                type="button"
                onClick={handleCopy}
                aria-label={copied ? "Response copied" : "Copy response"}
                title={copied ? "Copied" : "Copy response"}
                className="ragvion-btn inline-flex h-8 w-8 items-center justify-center rounded-lg text-muted hover:bg-black/[0.05] hover:text-ink dark:hover:bg-white/[0.08] cursor-pointer"
              >
                {copied ? <Check className="h-3.5 w-3.5 ragvion-success-pop" /> : <Copy className="h-3.5 w-3.5" />}
              </button>
            )}
            {previousUserPrompt && previousUserMessageId && onRegenerateResponse && (
              <button
                type="button"
                disabled={isBusy}
                onClick={() => onRegenerateResponse(previousUserMessageId, previousUserPrompt, message.generationConfig, message.id)}
                aria-label="Regenerate response"
                title={isBusy ? "Wait for the current response to finish" : "Regenerate response"}
                className="ragvion-btn inline-flex h-8 w-8 items-center justify-center rounded-lg text-muted hover:bg-black/[0.05] hover:text-ink disabled:cursor-not-allowed disabled:opacity-40 dark:hover:bg-white/[0.08] cursor-pointer"
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="my-5 group w-full min-w-0">
      {/* Minimal Header bar: Ragvion identity on left, streaming indicator / timing & Trace action on right */}
      <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1.5 mb-2.5 sm:mb-3 text-xs min-w-0">
        <div className="flex flex-wrap items-center gap-1.5 sm:gap-2 min-w-0">
          <RagvionLogo showWordmark={false} size="xs" />
          <span className="font-sans font-semibold text-ink text-[13px] tracking-tight shrink-0">Ragvion</span>
          {activeBadge && !isStreaming && (
            <span
              className={`ragvion-section-reveal font-sans text-[10px] sm:text-[10.5px] font-medium px-2 py-0.5 rounded-full border whitespace-nowrap shrink-0 ${activeBadge.badgeClass}`}
              data-response-type={resolvedResponseType || undefined}
              data-answer-source={resolvedAnswerSource || undefined}
              aria-label={`Answer source: ${activeBadge.label}`}
            >
              {activeBadge.label}
            </span>
          )}
          {isStreaming && message.content && (
            <span
              className="ragvion-live-dot inline-block w-1.5 h-1.5 rounded-full bg-ink/70"
              aria-label="Generating response"
            />
          )}
        </div>

        <div className="flex items-center gap-1.5 sm:gap-2 font-mono text-[11px] text-muted shrink-0">
          {meta?.execution_time_ms !== undefined && meta.execution_time_ms > 0 && (
            <span>{formatDuration(meta.execution_time_ms)}</span>
          )}
          {onOpenTrace && (
            <button
              type="button"
              onClick={onOpenTrace}
              className="ragvion-btn px-2 py-0.5 rounded-md hover:bg-stone dark:hover:bg-white/[0.08] text-muted hover:text-ink cursor-pointer flex items-center gap-1 font-sans"
              title="View execution trace, grounding check, and pipeline stages"
            >
              <Activity className="w-3 h-3" />
              <span>Trace</span>
            </button>
          )}
        </div>
      </div>

      {/* Main Content Area — Full comfortable reading width */}
      <div className="text-ink">
        {!isStreaming && isPostRetrievalGeneralFallback && (
          <div
            role="note"
            className="ragvion-banner-enter mb-3 rounded-xl border border-[var(--border-subtle)] bg-stone/50 dark:bg-white/[0.04] px-3.5 py-2.5 text-[12px] text-secondary leading-relaxed"
          >
            <span>{FALLBACK_EXPLANATION_TEXT}</span>
            {checkedDocNames.length > 0 && (
              <span className="block mt-1 text-[11px] text-muted truncate">
                Checked: {checkedDocNames.slice(0, 4).join(", ")}
                {checkedDocNames.length > 4 ? ` +${checkedDocNames.length - 4} more` : ""}
              </span>
            )}
          </div>
        )}
        {!isStreaming && (resolvedResponseType === "hybrid_grounded" || resolvedAnswerSource === "HYBRID") && (
          <div
            role="note"
            className="ragvion-banner-enter mb-3 rounded-xl border border-sky-500/20 bg-sky-500/[0.06] px-3.5 py-2 text-[11.5px] text-secondary leading-relaxed"
          >
            {HYBRID_EXPLANATION_TEXT}
          </div>
        )}
        <div>
          {message.content ? (
            <div data-ask-selection-scope="chat-message" className={isStreaming ? "assistant-stream-enter" : undefined}>
              <MarkdownRenderer
                content={message.content}
                isStreaming={isStreaming}
                responseFormat={meta?.response_format}
                citations={citations}
                onCitationClick={onCitationClick}
                activeCitationIndex={activeCitationIndex}
                onOpenEditor={
                  onOpenEditor
                    ? (payload) =>
                        onOpenEditor({
                          messageId: message.id,
                          title: payload.title || deriveEditorTitle(message.content, payload.contentType),
                          recipient: payload.recipient,
                          subject: payload.subject,
                          content: payload.content,
                          contentType: payload.contentType,
                        })
                    : undefined
                }
              />
            </div>
          ) : null}
        </div>
        {isStreaming && (
          <ThinkingIndicator stageId={message.streamStageId} stageMessage={message.streamStage} />
        )}
        {!message.content && !isStreaming && (
          <div className="text-sm text-muted italic">No response received.</div>
        )}

        {/* Grouped Citation Badges Row (One pill per document, clickable per passage index) */}
        {citations.length > 0 && (() => {
          const groupedByDoc = citations.reduce<
            {
              key: string;
              filename: string;
              items: CitationItem[];
              pages: number[];
            }[]
          >((acc, cit) => {
            const key = cit.document_id || cit.filename;
            const page =
              typeof cit.page_number === "number" && Number.isFinite(cit.page_number) && cit.page_number > 0
                ? cit.page_number
                : null;
            let entry = acc.find((g) => g.key === key);
            if (!entry) {
              entry = { key, filename: cit.filename, items: [], pages: [] };
              acc.push(entry);
            }
            entry.items.push(cit);
            if (page !== null && !entry.pages.includes(page)) entry.pages.push(page);
            return acc;
          }, []);

          return (
            <div className="ragvion-section-reveal mt-4 pt-3 border-t border-black/[0.06] dark:border-white/[0.06] flex flex-wrap items-center gap-2">
              <span className="text-[11px] font-medium uppercase tracking-wider text-muted mr-0.5 flex items-center gap-1">
                <FileText className="w-3 h-3" /> Sources:
              </span>
              {groupedByDoc.map((group) => {
                const sortedPages = [...group.pages].sort((a, b) => a - b);
                const pageLabel =
                  sortedPages.length === 0
                    ? ""
                    : sortedPages.length === 1
                    ? `p.${sortedPages[0]}`
                    : `p.${sortedPages[0]}–${sortedPages[sortedPages.length - 1]}`;
                const hasActive = group.items.some((it) => it.citation_index === activeCitationIndex);

                return (
                  <div
                    key={group.key}
                    className={`ragvion-btn text-[11.5px] pl-2.5 pr-1.5 py-1 rounded-full border inline-flex items-center gap-1.5 max-w-full ${
                      hasActive
                        ? "border-black/25 dark:border-white/25 bg-stone/80 dark:bg-white/[0.08] text-ink"
                        : "bg-paper dark:bg-white/[0.04] border-black/[0.08] dark:border-white/[0.08] text-ink/85"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => onCitationClick?.(group.items[0])}
                      className="inline-flex items-center gap-1 min-w-0 cursor-pointer hover:text-ink text-left"
                      title={
                        pageLabel
                          ? `Inspect excerpts from ${group.filename} (${pageLabel})`
                          : `Inspect excerpts from ${group.filename}`
                      }
                    >
                      <span className="truncate max-w-[135px] sm:max-w-[165px] font-medium">
                      {group.items[0]?.page_title || group.filename}
                    </span>
                      {pageLabel && (
                        <span className="text-muted font-mono shrink-0">&middot; {pageLabel}</span>
                      )}
                    </button>
                    {group.items[0]?.source_url &&
                      (group.items[0].source_url.startsWith("https://") ||
                        group.items[0].source_url.startsWith("http://")) && (
                        <a
                          href={group.items[0].source_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          aria-label={`Open source page ${group.items[0].source_url}`}
                          title={group.items[0].source_url}
                          className="text-muted hover:text-ink shrink-0 inline-flex items-center"
                        >
                          <ExternalLink className="w-3 h-3" />
                        </a>
                      )}
                    <span className="inline-flex items-center gap-1 shrink-0">
                      {group.items.map((cit) => {
                        const isActive = activeCitationIndex === cit.citation_index;
                        const hasCitPage =
                          typeof cit.page_number === "number" &&
                          Number.isFinite(cit.page_number) &&
                          cit.page_number > 0;
                        return (
                          <button
                            key={cit.citation_index}
                            type="button"
                            onClick={() => onCitationClick?.(cit)}
                            className={`ragvion-btn font-mono text-[10.5px] font-semibold px-1.5 py-0.5 rounded-full cursor-pointer ${
                              isActive
                                ? "bg-obsidian text-alabaster"
                                : "bg-black/[0.06] dark:bg-white/[0.08] text-ink/80 hover:bg-obsidian hover:text-alabaster"
                            }`}
                            title={
                              hasCitPage
                                ? `Jump to passage [${cit.citation_index}] (${cit.filename}, p.${cit.page_number})`
                                : `Jump to passage [${cit.citation_index}] (${cit.filename})`
                            }
                          >
                            {cit.citation_index}
                          </button>
                        );
                      })}
                    </span>
                  </div>
                );
              })}
            </div>
          );
        })()}

        {/* Suggested Follow-up Questions */}
        {followUps.length > 0 && (
          <div className="ragvion-section-reveal mt-3.5 flex flex-wrap gap-1.5">
            {followUps.map((prompt: string, fIdx: number) => (
              <button
                key={fIdx}
                type="button"
                onClick={() => onFollowUpClick?.(prompt)}
                className="ragvion-btn text-[12px] px-3 py-1 rounded-full border border-black/[0.11] dark:border-white/[0.13] bg-paper/75 dark:bg-white/[0.04] hover:bg-stone/70 dark:hover:bg-white/[0.09] text-ink/80 hover:text-ink cursor-pointer inline-flex items-center shadow-2xs hover:border-black/25 dark:hover:border-white/25 select-none"
              >
                <span>{prompt}</span>
              </button>
            ))}
          </div>
        )}

        {/* Message actions stay below the response and do not change its layout on hover. */}
        {message.content && (
          <div
            className={`mt-2 flex flex-wrap items-center justify-between gap-x-2 gap-y-1.5 text-xs transition-opacity duration-150 min-w-0 ${
              isStreaming ? "opacity-70" : "opacity-100 sm:opacity-0 sm:group-hover:opacity-100 focus-within:opacity-100"
            }`}
          >
            <time dateTime={message.createdAt} className="min-w-0 truncate font-mono text-[10.5px] text-muted/75">
              {formatMessageTimestamp(message.createdAt)}
            </time>
            <div className="ml-auto flex flex-wrap items-center justify-end gap-0.5 text-muted max-w-full">
              {/* Open Editor button for substantial editable documents (emails already show inline button) */}
              {canOpenInEditor && contentType !== "email_draft" && contentType !== "formal_letter" && onOpenEditor && (
                <button
                  type="button"
                  onClick={() =>
                    onOpenEditor({
                      messageId: message.id,
                      title: deriveEditorTitle(message.content, contentType),
                      content: message.content,
                      contentType,
                    })
                  }
                  aria-label="Open Editor"
                  title="Open in document editor"
                  className="ragvion-btn inline-flex h-8 items-center gap-1 rounded-lg px-2 text-[11.5px] font-medium text-muted hover:bg-black/[0.05] hover:text-ink dark:hover:bg-white/[0.08] cursor-pointer"
                >
                  <FileText className="w-3.5 h-3.5" />
                  <span className="hidden sm:inline">Open Editor</span>
                </button>
              )}

              {/* Copy button */}
              <button
                type="button"
                onClick={handleCopy}
                aria-label={copied ? "Response copied" : "Copy response"}
                title="Copy response to clipboard"
                className="ragvion-btn inline-flex h-8 w-8 items-center justify-center rounded-lg text-muted hover:bg-black/[0.05] hover:text-ink dark:hover:bg-white/[0.08] cursor-pointer"
              >
                {copied ? (
                  <Check className="w-3.5 h-3.5 ragvion-success-pop" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
              </button>

              {/* Regenerate button */}
              {!isStreaming && previousUserPrompt && previousUserMessageId && onRegenerateResponse && (
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => onRegenerateResponse(previousUserMessageId, previousUserPrompt, message.generationConfig, message.id)}
                  aria-label="Regenerate response"
                  title={isBusy ? "Wait for the current response to finish" : "Regenerate this response"}
                  className="ragvion-btn inline-flex h-8 w-8 items-center justify-center rounded-lg text-muted hover:bg-black/[0.05] hover:text-ink disabled:cursor-not-allowed disabled:opacity-40 dark:hover:bg-white/[0.08] cursor-pointer"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                </button>
              )}

              {/* Feedback buttons */}
              {!isStreaming && traceId && onFeedback && (
                <div className="flex items-center gap-0.5 ml-1 pl-1 border-l border-black/[0.08] dark:border-white/[0.08]">
                  <button
                    type="button"
                    disabled={feedbackSubmitting || message.feedbackScore === 1.0}
                    onClick={() => void submitFeedback(1.0)}
                    aria-label="Good response"
                    className={`ragvion-btn inline-flex h-8 w-8 items-center justify-center rounded-lg cursor-pointer ${
                      message.feedbackScore === 1.0
                        ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400"
                        : "hover:bg-black/[0.05] dark:hover:bg-white/[0.08] text-muted hover:text-ink"
                    }`}
                    aria-pressed={message.feedbackScore === 1.0}
                    title="Good response"
                  >
                    <ThumbsUp className="w-3.5 h-3.5" />
                  </button>
                  <button
                    ref={dislikeButtonRef}
                    type="button"
                    disabled={feedbackSubmitting}
                    onClick={() => { setFeedbackSubmitted(false); setFeedbackError(""); setFeedbackOpen(true); }}
                    aria-label="Poor response"
                    aria-expanded={feedbackOpen}
                    aria-controls={`feedback-popover-${message.id}`}
                    className={`ragvion-btn inline-flex h-8 w-8 items-center justify-center rounded-lg cursor-pointer ${
                      message.feedbackScore === 0.0
                        ? "bg-red-500/15 text-red-600 dark:text-red-400"
                        : "hover:bg-black/[0.05] dark:hover:bg-white/[0.08] text-muted hover:text-ink"
                    }`}
                    aria-pressed={message.feedbackScore === 0.0}
                    title="Poor response"
                  >
                    <ThumbsDown className="w-3.5 h-3.5" />
                  </button>
                </div>
              )}
            {/* Quick link to Sources if citations exist */}
            {!isStreaming && citations.length > 0 && onOpenSources && (
              <button
                type="button"
                onClick={onOpenSources}
                className="ragvion-btn h-8 px-2 rounded-lg text-[11px] sm:text-[11.5px] text-muted hover:text-ink hover:bg-black/[0.05] dark:hover:bg-white/[0.08] cursor-pointer flex items-center gap-1 font-medium whitespace-nowrap"
              >
                <span>Sources ({citations.length})</span>
              </button>
            )}
            </div>
          </div>
        )}
        {feedbackSubmitted && (
          <p role="status" className="ragvion-banner-enter mt-2 text-xs text-emerald-700 dark:text-emerald-400">Thanks for your feedback. It helps me improve Ragvion.</p>
        )}
      </div>
      <FeedbackPopover
        id={message.id}
        open={feedbackOpen}
        anchorRef={dislikeButtonRef}
        reason={feedbackReason}
        comment={feedbackComment}
        submitting={feedbackSubmitting}
        error={feedbackError}
        onReasonChange={setFeedbackReason}
        onCommentChange={setFeedbackComment}
        onClose={() => setFeedbackOpen(false)}
        onSubmit={() => void submitFeedback(0, feedbackReason || undefined, feedbackComment || undefined)}
      />
    </div>
  );
},
  (prev, next) =>
    prev.message === next.message &&
    prev.isStreaming === next.isStreaming &&
    prev.isBusy === next.isBusy &&
    prev.activeCitationIndex === next.activeCitationIndex &&
    prev.isGuest === next.isGuest &&
    prev.previousUserPrompt === next.previousUserPrompt
);
