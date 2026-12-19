"use client";

import React, { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import Link from "next/link";
import {
  Activity,
  Archive,
  ArchiveRestore,
  ChevronsUpDown,
  Folder,
  LogIn,
  LogOut,
  MoreHorizontal,
  PanelLeft,
  Pin,
  Pencil,
  Plus,
  Search,
  CircleDot,
  FileText,
  Shield,
  Settings,
  Trash2,
  X,
} from "@/components/icons";
import { ActiveTab, ChatSession } from "@/lib/types";
import {
  ConversationInitStatus,
  ConversationRefreshStatus,
  resolveSidebarDisplayMode,
} from "@/lib/conversationCache";
import { RagvionLogo } from "../shared/RagvionLogo";
import { UserAvatar } from "../shared/UserAvatar";
import { ConfirmDialog } from "../shared/ConfirmDialog";
import { useAnimatedPresence } from "@/lib/motion";

interface SidebarProps {
  authStatus: "loading" | "authenticated" | "unauthenticated" | "error";
  authError: string | null;
  onRetryAuth: () => void;
  conversationsLoading: boolean;
  conversationInitStatus?: ConversationInitStatus;
  conversationRefreshStatus?: ConversationRefreshStatus;
  conversationInitError?: string | null;
  onRetryConversations?: () => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
  onNewChat: () => void;
  onOpenSearch: () => void;
  documentCount: number;
  sessions: ChatSession[];
  activeSessionId: string;
  isLanding: boolean;
  onSelectSession: (id: string) => void;
  onPrefetchSession?: (id: string) => void;
  onRenameSession: (id: string, title: string) => Promise<void>;
  onDeleteSession: (id: string) => Promise<void>;
  onUpdateSessionState: (id: string, state: { is_pinned?: boolean; is_unread?: boolean; is_archived?: boolean }) => Promise<void>;
  onClearGuestSession: () => void;
  isGuest: boolean;
  userName: string;
  userEmail: string;
  avatarUrl?: string | null;
  onSignOut: () => Promise<void>;
}

function areSidebarPropsEqual(previous: SidebarProps, next: SidebarProps): boolean {
  if (
    previous.authStatus !== next.authStatus ||
    previous.authError !== next.authError ||
    previous.conversationsLoading !== next.conversationsLoading ||
    previous.conversationInitStatus !== next.conversationInitStatus ||
    previous.conversationInitError !== next.conversationInitError ||
    previous.collapsed !== next.collapsed ||
    previous.mobileOpen !== next.mobileOpen ||
    previous.activeTab !== next.activeTab ||
    previous.documentCount !== next.documentCount ||
    previous.activeSessionId !== next.activeSessionId ||
    previous.isLanding !== next.isLanding ||
    previous.isGuest !== next.isGuest ||
    previous.userName !== next.userName ||
    previous.userEmail !== next.userEmail ||
    previous.avatarUrl !== next.avatarUrl ||
    previous.sessions.length !== next.sessions.length
  ) return false;

  if (previous.sessions === next.sessions) return true;

  for (let i = 0; i < previous.sessions.length; i += 1) {
    const left = previous.sessions[i];
    const right = next.sessions[i];
    if (
      left.id !== right.id ||
      left.workspaceId !== right.workspaceId ||
      left.title !== right.title ||
      left.updatedAt !== right.updatedAt ||
      left.messageCount !== right.messageCount ||
      left.isPinned !== right.isPinned ||
      left.isUnread !== right.isUnread ||
      left.isArchived !== right.isArchived ||
      left.pinnedAt !== right.pinnedAt
    ) return false;
  }
  return true;
}

export const Sidebar = React.memo(function Sidebar({
  authStatus,
  authError,
  onRetryAuth,
  conversationsLoading,
  conversationInitStatus,
  conversationInitError,
  onRetryConversations,
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
  activeTab,
  onSelectTab,
  onNewChat,
  onOpenSearch,
  documentCount,
  sessions,
  activeSessionId,
  isLanding,
  onSelectSession,
  onPrefetchSession,
  onRenameSession,
  onDeleteSession,
  onUpdateSessionState,
  onClearGuestSession,
  isGuest,
  userName,
  userEmail,
  avatarUrl,
  onSignOut,
}: SidebarProps) {
  const [profileMenuOpen, setProfileMenuOpen] = useState(false);
  const [openMenuSessionId, setOpenMenuSessionId] = useState<string | null>(null);
  const [sessionMenuPosition, setSessionMenuPosition] = useState<{ top: number; left: number } | null>(null);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState("");
  const [showingArchived, setShowingArchived] = useState(false);
  const [deleteSessionTarget, setDeleteSessionTarget] = useState<ChatSession | null>(null);
  const [deletingSession, setDeletingSession] = useState(false);
  const [deleteSessionError, setDeleteSessionError] = useState("");
  const { shouldRender: renderMobileDrawer, isClosing: closingMobileDrawer } =
    useAnimatedPresence(mobileOpen, 200);

  const profileMenuRef = useRef<HTMLDivElement>(null);
  const profileMenuPopoverRef = useRef<HTMLDivElement>(null);
  const sessionMenuRef = useRef<HTMLDivElement>(null);
  const sessionMenuPortalRef = useRef<HTMLDivElement>(null);
  const hoverPrefetchTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (hoverPrefetchTimerRef.current) clearTimeout(hoverPrefetchTimerRef.current);
    };
  }, []);

  // Close popovers on outside click or Escape
  useEffect(() => {
    const handlePointerDown = (e: MouseEvent) => {
      if (
        !profileMenuRef.current?.contains(e.target as Node) &&
        !profileMenuPopoverRef.current?.contains(e.target as Node)
      ) {
        setProfileMenuOpen(false);
      }
      if (
        !sessionMenuRef.current?.contains(e.target as Node) &&
        !sessionMenuPortalRef.current?.contains(e.target as Node)
      ) {
        setOpenMenuSessionId(null);
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setProfileMenuOpen(false);
        setOpenMenuSessionId(null);
        setEditingId(null);
        if (mobileOpen) onCloseMobile();
      }
    };
    const handleScroll = () => setOpenMenuSessionId(null);
    document.addEventListener("mousedown", handlePointerDown);
    window.addEventListener("keydown", handleKeyDown);
    window.addEventListener("scroll", handleScroll, true);
    return () => {
      document.removeEventListener("mousedown", handlePointerDown);
      window.removeEventListener("keydown", handleKeyDown);
      window.removeEventListener("scroll", handleScroll, true);
    };
  }, [mobileOpen, onCloseMobile]);

  const byRecentActivity = (a: ChatSession, b: ChatSession) => {
    const ta = a.updatedAt ? new Date(a.updatedAt).getTime() : 0;
    const tb = b.updatedAt ? new Date(b.updatedAt).getTime() : 0;
    return tb - ta;
  };
  const pinnedSessions = sessions
    .filter((session) => session.isPinned && !session.isArchived)
    .sort((a, b) => {
      const ta = a.pinnedAt ? new Date(a.pinnedAt).getTime() : 0;
      const tb = b.pinnedAt ? new Date(b.pinnedAt).getTime() : 0;
      return tb - ta || byRecentActivity(a, b);
    });
  const archivedSessions = sessions.filter((session) => session.isArchived).sort(byRecentActivity);
  const recentSessions = sessions
    .filter((session) => !session.isArchived && !session.isPinned)
    .sort(byRecentActivity);
  const sortedSessions = showingArchived ? archivedSessions : recentSessions;
  const collapsedPinnedSession = pinnedSessions[0];
  const resolvedConversationInitStatus: ConversationInitStatus =
    conversationInitStatus ??
    (sessions.length > 0 ? "ready" : conversationsLoading ? "initializing" : "idle");
  const sidebarListMode = resolveSidebarDisplayMode({
    authStatus,
    conversationInitStatus: resolvedConversationInitStatus,
    sessionCount: sortedSessions.length,
  });

  const displayName = authStatus === "loading" || authStatus === "error" ? "" : !isGuest && userName?.trim() ? userName.trim() : "Guest";
  const initialLetter = displayName.slice(0, 1).toUpperCase() || "R";
  const nextParam = encodeURIComponent(`/?tab=${activeTab}`);

  const navItems: Array<{
    id: string;
    label: string;
    icon: React.ComponentType<{ className?: string }>;
    active: boolean;
    badge?: number;
    onClick: () => void;
  }> = [
    {
      id: "new_chat",
      label: "New chat",
      icon: Plus,
      active: activeTab === "ask" && isLanding && !activeSessionId,
      onClick: () => {
        onNewChat();
        onCloseMobile();
      },
    },
    {
      id: "search",
      label: "Search",
      icon: Search,
      active: false,
      onClick: () => {
        onOpenSearch();
        onCloseMobile();
      },
    },
    {
      id: "documents",
      label: "Documents",
      icon: Folder,
      active: activeTab === "documents",
      badge: documentCount > 0 ? documentCount : undefined,
      onClick: () => {
        onSelectTab("documents");
        onCloseMobile();
      },
    },
    {
      id: "eval",
      label: "Eval & Traces",
      icon: Activity,
      active: activeTab === "eval",
      onClick: () => {
        onSelectTab("eval");
        onCloseMobile();
      },
    },
  ];

  const renderSessionRow = (s: ChatSession) => {
    const isActive = activeTab === "ask" && s.id === activeSessionId;
    const isEditing = editingId === s.id;
    const menuOpen = openMenuSessionId === s.id;

    if (isEditing) {
      return (
        <form
          key={s.id}
          onSubmit={async (e) => {
            e.preventDefault();
            const trimmed = editingTitle.trim();
            if (trimmed) await onRenameSession(s.id, trimmed);
            setEditingId(null);
          }}
          className="px-1 py-0.5"
        >
          <input
            autoFocus
            value={editingTitle}
            onChange={(e) => setEditingTitle(e.target.value)}
            onBlur={() => setEditingId(null)}
            onKeyDown={(e) => {
              if (e.key === "Escape") setEditingId(null);
            }}
            className="w-full h-9 px-2.5 rounded-[8px] bg-paper border border-ink/25 text-[13.5px] text-ink outline-none"
          />
        </form>
      );
    }

    return (
      <div
        key={s.id}
        className={`group relative flex items-center h-9 rounded-[8px] transition-colors duration-[200ms] ease-[var(--motion-ease-out)] ${
          isActive
            ? "bg-[var(--accent-subtle)] text-ink font-medium"
            : "text-secondary hover:text-ink hover:bg-[var(--surface-hover)]"
        }`}
      >
        <button
          type="button"
          onClick={() => {
            onSelectSession(s.id);
            onCloseMobile();
          }}
          onMouseEnter={() => {
            if (!onPrefetchSession || s.id === activeSessionId) return;
            if (hoverPrefetchTimerRef.current) clearTimeout(hoverPrefetchTimerRef.current);
            hoverPrefetchTimerRef.current = setTimeout(() => {
              onPrefetchSession(s.id);
            }, 90);
          }}
          onMouseLeave={() => {
            if (hoverPrefetchTimerRef.current) {
              clearTimeout(hoverPrefetchTimerRef.current);
              hoverPrefetchTimerRef.current = null;
            }
          }}
          onFocus={() => {
            if (onPrefetchSession && s.id !== activeSessionId) onPrefetchSession(s.id);
          }}
          title={s.title}
          className="flex-1 min-w-0 h-full px-2.5 text-left text-[13.5px] truncate cursor-pointer flex items-center gap-2"
        >
          {s.isPinned ? (
            <Pin className="w-3 h-3 shrink-0 text-muted/75" aria-hidden="true" />
          ) : (
            <span className="w-3 h-3 shrink-0" aria-hidden="true" />
          )}
          {s.isUnread && <span className="inline-block w-1.5 h-1.5 rounded-full bg-blue-500 shrink-0" aria-label="Unread" />}
          <span className="min-w-0 truncate">{s.title}</span>
        </button>

        {!isGuest && (
          <div
            className={`pr-1.5 shrink-0 transition-opacity ${
              menuOpen ? "opacity-100" : "opacity-100 md:opacity-0 md:group-hover:opacity-100 focus-within:opacity-100"
            }`}
          >
            <button
              type="button"
              aria-label={`Actions for ${s.title}`}
              aria-expanded={menuOpen}
              onClick={(e) => {
                e.stopPropagation();
                if (openMenuSessionId === s.id) {
                  setOpenMenuSessionId(null);
                } else {
                  const rect = e.currentTarget.getBoundingClientRect();
                  const menuWidth = 192;
                  const menuHeight = 224;
                  const margin = 8;
                  const top = rect.bottom + menuHeight + margin > window.innerHeight
                    ? Math.max(margin, rect.top - menuHeight - 2)
                    : rect.bottom + 2;
                  const left = Math.max(
                    margin,
                    Math.min(rect.right - menuWidth, window.innerWidth - menuWidth - margin),
                  );
                  setSessionMenuPosition({ top, left });
                  setOpenMenuSessionId(s.id);
                }
              }}
              className="w-6 h-6 rounded-md flex items-center justify-center text-muted hover:text-ink hover:bg-black/10 dark:hover:bg-white/10 cursor-pointer"
            >
              <MoreHorizontal className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        {!isGuest && menuOpen && sessionMenuPosition && typeof document !== "undefined" && createPortal(
          <div
            ref={sessionMenuPortalRef}
            role="menu"
            style={{ position: "fixed", top: sessionMenuPosition.top, left: sessionMenuPosition.left }}
            className="ragvion-popover-enter z-[100] w-48 max-h-[calc(100dvh-16px)] overflow-y-auto rounded-xl bg-[#252523] text-[#f1f1ed] border border-white/10 shadow-[0_12px_30px_rgba(0,0,0,0.28)] p-1.5 text-[13px]"
          >
            <button
              type="button"
              role="menuitem"
              onClick={async (e) => {
                e.stopPropagation(); setOpenMenuSessionId(null);
                await onUpdateSessionState(s.id, { is_unread: !s.isUnread });
              }}
              className="w-full px-2.5 py-2 rounded-lg flex items-center gap-2.5 hover:bg-white/10 cursor-pointer text-left"
            >
              <CircleDot className="w-3.5 h-3.5 text-white/65" />
              <span>{s.isUnread ? "Mark as read" : "Mark as unread"}</span>
            </button>
            <button
              type="button"
              role="menuitem"
              onClick={async (e) => {
                e.stopPropagation(); setOpenMenuSessionId(null);
                await onUpdateSessionState(s.id, { is_pinned: !s.isPinned });
              }}
              className="w-full px-2.5 py-2 rounded-lg flex items-center gap-2.5 hover:bg-white/10 cursor-pointer text-left"
            >
              <Pin className="w-3.5 h-3.5 text-white/65" />
              <span>{s.isPinned ? "Unpin" : "Pin"}</span>
            </button>
            <button
              type="button"
              role="menuitem"
              onClick={(e) => {
                e.stopPropagation();
                setOpenMenuSessionId(null);
                setEditingId(s.id);
                setEditingTitle(s.title);
              }}
              className="w-full px-2.5 py-2 rounded-lg flex items-center gap-2.5 hover:bg-white/10 cursor-pointer text-left"
            >
              <Pencil className="w-3.5 h-3.5 text-muted" />
              <span>Rename</span>
            </button>
            <button
              type="button"
              role="menuitem"
              onClick={async (e) => {
                e.stopPropagation(); setOpenMenuSessionId(null);
                await onUpdateSessionState(s.id, { is_archived: !s.isArchived });
              }}
              className="w-full px-2.5 py-2 rounded-lg flex items-center gap-2.5 hover:bg-white/10 cursor-pointer text-left"
            >
              {s.isArchived ? <ArchiveRestore className="w-3.5 h-3.5 text-white/65" /> : <Archive className="w-3.5 h-3.5 text-white/65" />}
              <span>{s.isArchived ? "Restore" : "Archive"}</span>
            </button>
            <div className="my-1 border-t border-white/10" />
            <button
              type="button"
              role="menuitem"
              onClick={async (e) => {
                e.stopPropagation();
                setOpenMenuSessionId(null);
                setDeleteSessionError("");
                setDeleteSessionTarget(s);
              }}
              className="w-full px-2.5 py-2 rounded-lg flex items-center gap-2.5 text-red-400 hover:bg-red-500/10 cursor-pointer text-left"
            >
              <Trash2 className="w-3.5 h-3.5" />
              <span>Delete</span>
            </button>
          </div>,
          document.body,
        )}
      </div>
    );
  };

  const renderSidebarBody = (isCollapsedView: boolean, isMobileDrawer: boolean) => {
    const innerTrackWidth = isMobileDrawer ? "w-full" : "w-[260px]";
    return (
      <div className="relative flex flex-col h-full w-full select-none">
        {/* Clipped inner column keeps text non-wrapping & prevents layout jitter during width animation */}
        <div className="flex flex-col h-full w-full overflow-hidden">
          {/* Constant h-14 Brand Header + Collapse/Expand Toggle (zero vertical or horizontal shift) */}
          <div className="h-14 shrink-0 px-3 flex items-center justify-between">
            {isMobileDrawer ? (
              <RagvionLogo showWordmark size="sm" />
            ) : isCollapsedView ? (
              <button
                type="button"
                onClick={onToggleCollapse}
                aria-label="Expand sidebar"
                title="Expand sidebar"
                className="group relative w-[44px] h-9 rounded-[8px] flex items-center justify-center text-secondary hover:text-ink hover:bg-[var(--surface-hover)] transition-colors duration-150 cursor-pointer shrink-0"
              >
                <span className="transition-opacity duration-150 group-hover:opacity-0">
                  <RagvionLogo showWordmark={false} />
                </span>
                <span className="absolute inset-0 flex items-center justify-center opacity-0 transition-opacity duration-150 group-hover:opacity-100">
                  <PanelLeft className="w-[18px] h-[18px]" />
                </span>
              </button>
            ) : (
              <button
                type="button"
                onClick={() => {
                  onNewChat();
                  onCloseMobile();
                }}
                aria-label="Ragvion Home / New chat"
                title="Ragvion"
                className="flex items-center min-w-0 focus:outline-none cursor-pointer hover:opacity-90 transition-opacity duration-150"
              >
                <span className="w-[44px] h-9 flex items-center justify-center shrink-0">
                  <RagvionLogo showWordmark={false} />
                </span>
                <span className="ragvion-sidebar-label font-serif text-[20px] tracking-[-0.02em] font-medium text-ink leading-none">
                  Ragvion
                </span>
              </button>
            )}

            {isMobileDrawer ? (
              <button
                type="button"
                onClick={onCloseMobile}
                aria-label="Close navigation drawer"
                className="w-8 h-8 rounded-lg flex items-center justify-center text-secondary hover:text-ink hover:bg-[var(--surface-hover)] transition-colors duration-150 cursor-pointer shrink-0"
              >
                <X className="w-[18px] h-[18px]" />
              </button>
            ) : (
              <button
                type="button"
                onClick={onToggleCollapse}
                aria-label="Collapse sidebar"
                title="Collapse sidebar"
                tabIndex={isCollapsedView ? -1 : 0}
                className={`ragvion-sidebar-label w-8 h-8 rounded-lg flex items-center justify-center text-secondary hover:text-ink hover:bg-[var(--surface-hover)] transition-colors duration-150 cursor-pointer shrink-0 ${
                  isCollapsedView ? "pointer-events-none" : ""
                }`}
              >
                <PanelLeft className="w-[18px] h-[18px]" />
              </button>
            )}
          </div>

          {/* Primary Vertical Navigation (fixed 44px icon rail => exact x=34px center in both states) */}
          <nav aria-label="Workspace navigation" className="px-3 space-y-0.5 shrink-0">
            {navItems.map((item) => {
              const Icon = item.icon;
              return (
                <div key={item.id} className="relative">
                  <button
                    type="button"
                    onClick={item.onClick}
                    aria-label={item.label}
                    title={isCollapsedView ? item.label : undefined}
                    className={`group/nav relative w-full h-[40px] rounded-[8px] flex items-center transition-colors duration-150 ease-[var(--motion-ease-sidebar)] cursor-pointer overflow-hidden ${
                      item.active
                        ? "bg-[var(--accent-subtle)] text-ink font-medium"
                        : "text-secondary hover:text-ink hover:bg-[var(--surface-hover)]"
                    }`}
                  >
                    <span className="w-[44px] h-[40px] flex items-center justify-center shrink-0">
                      <Icon className="w-[18px] h-[18px] shrink-0" />
                    </span>
                    <span className="ragvion-sidebar-label flex-1 flex items-center justify-between pr-2.5 min-w-0">
                      <span className="text-[14px] leading-none truncate">{item.label}</span>
                      {item.badge !== undefined && (
                        <span className="text-[11px] font-mono px-1.5 py-0.5 rounded-md bg-paper/80 text-muted border border-[var(--border-subtle)] ml-2 shrink-0">
                          {item.badge}
                        </span>
                      )}
                    </span>
                  </button>
                </div>
              );
            })}
          </nav>

          {/* Pinned quick-access icon shown softly when collapsed */}
          {!isMobileDrawer && !isGuest && collapsedPinnedSession && isCollapsedView && (
            <div className="px-3 mt-2 shrink-0">
              <button
                type="button"
                onClick={() => onSelectSession(collapsedPinnedSession.id)}
                aria-label="Open pinned conversation"
                title={collapsedPinnedSession.title}
                className="w-[44px] h-9 rounded-[8px] flex items-center justify-center text-muted hover:text-ink hover:bg-[var(--surface-hover)] transition-colors duration-150 cursor-pointer"
              >
                <Pin className="w-4 h-4" />
              </button>
            </div>
          )}

          {/* Scrollable Recent Conversations — stays mounted with fixed inner width & smooth opacity fade */}
          <div
            ref={sessionMenuRef}
            aria-hidden={isCollapsedView}
            className={`ragvion-sidebar-section flex-1 min-h-0 flex flex-col mt-3 ${innerTrackWidth} shrink-0`}
          >
            {!showingArchived && pinnedSessions.length > 0 && (
              <>
                <div className="border-t border-[var(--border-subtle)] mx-3 mb-2.5 shrink-0" />
                <div className="px-5 mb-1.5 shrink-0">
                  <span className="text-[11.5px] font-medium text-muted tracking-wide whitespace-nowrap">Pinned</span>
                </div>
                <div className="max-h-[30dvh] shrink-0 overflow-y-auto px-3 pb-2 space-y-0.5 overscroll-contain">
                  {pinnedSessions.map(renderSessionRow)}
                </div>
              </>
            )}
            <div className="border-t border-[var(--border-subtle)] mx-3 mb-2.5 shrink-0" />
            <div className="px-5 mb-1.5 flex items-center justify-between shrink-0">
              <button
                type="button"
                tabIndex={isCollapsedView ? -1 : 0}
                onClick={() => setShowingArchived((value) => !value)}
                className="text-[11.5px] font-medium text-muted tracking-wide hover:text-ink cursor-pointer whitespace-nowrap"
              >
                {showingArchived ? "Archived" : "Recents"}
              </button>
              {!isGuest && (
                <button
                  type="button"
                  tabIndex={isCollapsedView ? -1 : 0}
                  onClick={() => setShowingArchived((value) => !value)}
                  className="text-[11px] text-muted hover:text-ink cursor-pointer whitespace-nowrap"
                >
                  {showingArchived ? "Show recents" : "Archived"}
                </button>
              )}
              {isGuest && sortedSessions.length > 0 && (
                <button
                  type="button"
                  tabIndex={isCollapsedView ? -1 : 0}
                  onClick={onClearGuestSession}
                  className="text-[11px] text-muted hover:text-ink transition-colors duration-150 cursor-pointer whitespace-nowrap"
                  title="Clear temporary guest chats"
                >
                  Clear
                </button>
              )}
            </div>

            <div className="flex-1 min-h-0 overflow-y-auto px-3 pb-3 space-y-0.5 overscroll-contain">
              {sidebarListMode === "skeleton" ? (
                <div className="space-y-2.5 px-2.5 py-2" aria-label="Loading conversations">
                  {["w-4/5", "w-3/5", "w-2/3"].map((width) => <div key={width} className={`h-3 ${width} rounded ragvion-skeleton`} />)}
                </div>
              ) : sidebarListMode === "error" ? (
                <div className="px-2.5 py-2 space-y-1.5">
                  <p className="text-[12px] text-muted m-0 leading-relaxed">
                    {conversationInitError || "Couldn’t load conversations."}
                  </p>
                  {onRetryConversations && (
                    <button
                      type="button"
                      tabIndex={isCollapsedView ? -1 : 0}
                      onClick={onRetryConversations}
                      className="text-xs font-medium text-ink underline underline-offset-2 cursor-pointer"
                    >
                      Retry
                    </button>
                  )}
                </div>
              ) : sortedSessions.length === 0 ? (
                <p className="px-2.5 py-2 text-[12.5px] text-muted/80 leading-relaxed m-0">
                  {isGuest
                    ? "Your current conversation threads appear here."
                    : showingArchived ? "No archived conversations." : "No recent conversations yet."}
                </p>
              ) : (
                sortedSessions.map(renderSessionRow)
              )}
            </div>
          </div>

          {/* Persistent Bottom Profile & Account Section (constant x=34px avatar rail) */}
          <div
            ref={profileMenuRef}
            className="shrink-0 border-t border-[var(--border-subtle)] px-3 py-2.5 relative"
          >
            {authStatus === "loading" ? (
              <div
                className="w-full min-w-0 flex items-center"
                aria-label="Restoring your session"
              >
                <span className="w-[44px] h-9 flex items-center justify-center shrink-0">
                  <div className="w-8 h-8 rounded-full ragvion-skeleton shrink-0" />
                </span>
                <div className="ragvion-sidebar-label space-y-1.5 flex-1 min-w-0 pl-1">
                  <div className="h-3 w-24 rounded ragvion-skeleton" />
                  <div className="h-2.5 w-32 rounded ragvion-skeleton" />
                </div>
              </div>
            ) : authStatus === "error" ? (
              <div className="ragvion-sidebar-section px-2 py-2">
                <p className="text-xs text-secondary m-0">Couldn’t restore your session.</p>
                {authError && <p className="text-[11px] text-muted mt-1 mb-0 line-clamp-2">{authError}</p>}
                <button type="button" onClick={onRetryAuth} className="mt-2 text-xs font-medium text-ink underline underline-offset-2 cursor-pointer">Retry</button>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => setProfileMenuOpen((p) => !p)}
                aria-label="Account menu"
                aria-expanded={profileMenuOpen}
                title={isCollapsedView ? displayName : undefined}
                className="w-full rounded-[10px] hover:bg-[var(--surface-hover)] transition-colors duration-150 cursor-pointer flex items-center py-1 overflow-hidden"
              >
                <span className="w-[44px] h-9 flex items-center justify-center shrink-0">
                  <UserAvatar name={displayName} avatarUrl={!isGuest ? avatarUrl : null} size="sm" />
                </span>
                <span className="ragvion-sidebar-label flex-1 min-w-0 flex items-center justify-between gap-2 pr-2 pl-0.5 text-left">
                  <span className="min-w-0">
                    <span className="block text-[13.5px] font-medium text-ink truncate leading-tight">
                      {displayName}
                    </span>
                    <span className="block text-[11.5px] text-muted truncate leading-tight mt-0.5">
                      {isGuest ? "Guest session" : userEmail || "Personal workspace"}
                    </span>
                  </span>
                  <ChevronsUpDown className="w-3.5 h-3.5 text-muted shrink-0" />
                </span>
              </button>
            )}
          </div>
        </div>

        {/* Upward / Floating Profile Dropdown (outside overflow-hidden inner track so it never clips) */}
        {profileMenuOpen && authStatus !== "loading" && authStatus !== "error" && (
          <div
            ref={profileMenuPopoverRef}
            role="menu"
            className={`ragvion-popover-enter z-50 rounded-2xl bg-paper border border-[var(--border-subtle)] shadow-2xl p-1.5 text-[13.5px] ${
              isCollapsedView
                ? "fixed left-[74px] bottom-3 w-60"
                : "absolute bottom-[64px] left-3 right-3"
            }`}
          >
            <div className="px-2.5 py-2 border-b border-[var(--border-subtle)] mb-1">
              <div className="text-xs font-medium text-ink truncate">{displayName}</div>
              <div className="text-[11.5px] text-muted truncate">
                {isGuest ? "Not signed in · Ephemeral session" : userEmail}
              </div>
            </div>

            <button
              type="button"
              role="menuitem"
              onClick={() => {
                setProfileMenuOpen(false);
                onSelectTab("settings");
                onCloseMobile();
              }}
              className="w-full px-2.5 py-2 rounded-lg flex items-center gap-2.5 text-ink hover:bg-[var(--surface-hover)] transition-colors duration-150 cursor-pointer text-left"
            >
              <Settings className="w-4 h-4 text-muted shrink-0" />
              <span>Settings</span>
            </button>

            <Link
              href="/privacy"
              role="menuitem"
              onClick={() => {
                setProfileMenuOpen(false);
                onCloseMobile();
              }}
              className="w-full px-2.5 py-2 rounded-lg flex items-center gap-2.5 text-ink hover:bg-[var(--surface-hover)] transition-colors duration-150 cursor-pointer"
            >
              <Shield className="w-4 h-4 text-muted shrink-0" aria-hidden="true" />
              <span>Privacy Policy</span>
            </Link>
            <Link
              href="/terms"
              role="menuitem"
              onClick={() => {
                setProfileMenuOpen(false);
                onCloseMobile();
              }}
              className="w-full px-2.5 py-2 rounded-lg flex items-center gap-2.5 text-ink hover:bg-[var(--surface-hover)] transition-colors duration-150 cursor-pointer"
            >
              <FileText className="w-4 h-4 text-muted shrink-0" aria-hidden="true" />
              <span>Terms of Service</span>
            </Link>

            <div className="border-t border-[var(--border-subtle)] my-1" />

            {isGuest ? (
              <Link
                href={`/auth?mode=login&next=${nextParam}`}
                onClick={() => {
                  setProfileMenuOpen(false);
                  onCloseMobile();
                }}
                className="w-full px-2.5 py-2 rounded-lg flex items-center gap-2.5 text-ink hover:bg-[var(--surface-hover)] transition-colors duration-150 cursor-pointer font-medium"
              >
                <LogIn className="w-4 h-4 text-muted shrink-0" />
                <span>Sign in / Create account</span>
              </Link>
            ) : (
              <button
                type="button"
                role="menuitem"
                onClick={async () => {
                  setProfileMenuOpen(false);
                  onCloseMobile();
                  await onSignOut();
                }}
                className="w-full px-2.5 py-2 rounded-lg flex items-center gap-2.5 text-ink hover:bg-[var(--surface-hover)] transition-colors duration-150 cursor-pointer text-left"
              >
                <LogOut className="w-4 h-4 text-muted shrink-0" />
                <span>Log out</span>
              </button>
            )}
          </div>
        )}
      </div>
    );
  };

  return (
    <>
      {/* Desktop Persistent Collapsible Sidebar (Expanded 260px / Collapsed 68px, 220ms) */}
      <aside
        aria-label="Primary sidebar"
        data-collapsed={collapsed ? "true" : "false"}
        className="ragvion-sidebar-shell hidden md:flex shrink-0 h-[100dvh] bg-sidebar border-r border-[var(--border-subtle)] relative z-30"
      >
        {renderSidebarBody(collapsed, false)}
      </aside>

      {/* Mobile Slide-In Drawer (< 768px) */}
      {renderMobileDrawer && (
        <div
          className="fixed inset-0 z-50 md:hidden flex"
          role="dialog"
          aria-modal="true"
          aria-label="Mobile navigation"
        >
          <div
            className={`relative z-10 w-[296px] max-w-[85vw] h-[100dvh] bg-sidebar border-r border-[var(--border-subtle)] shadow-2xl flex flex-col ${
              closingMobileDrawer ? "ragvion-drawer-exit" : "ragvion-drawer-enter"
            }`}
            onClick={(e) => e.stopPropagation()}
          >
            {renderSidebarBody(false, true)}
          </div>
          <div
            className={`flex-1 bg-black/55 ${
              closingMobileDrawer ? "ragvion-backdrop-exit" : "ragvion-backdrop-enter"
            }`}
            onClick={onCloseMobile}
          />
        </div>
      )}

      <ConfirmDialog
        open={Boolean(deleteSessionTarget)}
        title="Delete conversation?"
        description={
          <>
            This will permanently delete <strong className="font-semibold text-ink">“{deleteSessionTarget?.title}”</strong> and its messages. This action can’t be undone.
          </>
        }
        confirmLabel="Delete conversation"
        busyLabel="Deleting conversation…"
        busy={deletingSession}
        error={deleteSessionError}
        onCancel={() => {
          if (!deletingSession) setDeleteSessionTarget(null);
        }}
        onConfirm={async () => {
          if (!deleteSessionTarget || deletingSession) return;
          setDeletingSession(true);
          setDeleteSessionError("");
          try {
            await onDeleteSession(deleteSessionTarget.id);
            setDeleteSessionTarget(null);
          } catch {
            setDeleteSessionError("The conversation couldn’t be deleted. Try again.");
          } finally {
            setDeletingSession(false);
          }
        }}
      />
    </>
  );
}, areSidebarPropsEqual);

