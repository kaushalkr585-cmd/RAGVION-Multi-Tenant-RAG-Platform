"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Camera,
  CheckCircle2,
  EyeOff,
  KeyRound,
  Loader2,
  LogOut,
  Moon,
  Palette,
  Plug,
  Shield,
  Sun,
  Trash2,
  User,
} from "@/components/icons";
import {
  GitHubConnectorStatus,
  KnowledgeMode,
  NotionConnectorStatus,
  RagvionPreferences,
  ThemeMode,
  UserAccountState,
} from "@/lib/types";
import {
  disconnectGitHub,
  disconnectNotion,
  getGitHubOAuthUrl,
  getGitHubStatus,
  getNotionOAuthUrl,
  getNotionStatus,
} from "@/lib/api";
import { GoogleDriveIcon } from "./GoogleDriveIcon";
import { GitHubMark } from "./GitHubConnectorCard";
import { NotionMark } from "./NotionConnectorCard";
import { UserAvatar } from "./shared/UserAvatar";
import { AccentColorSelector } from "./AccentColorSelector";
import { useTheme } from "./ThemeProvider";
import { DEFAULT_ACCENT_COLOR } from "@/lib/accent";

type SettingsSection = "account" | "appearance" | "privacy" | "integrations";

interface SettingsViewProps {
  account: UserAccountState;
  theme: ThemeMode;
  onChangeTheme: (theme: ThemeMode) => void;
  onSignOut: () => Promise<void>;
  onChangePassword: (currentPassword: string, newPassword: string) => Promise<void>;
  onUploadAvatar: (file: File) => Promise<void>;
  onRemoveAvatar: () => Promise<void>;
  onConnectDrive: (switchAccount?: boolean) => Promise<void>;
  onDisconnectDrive: () => Promise<void>;
  onSavePreferences: (prefs: RagvionPreferences) => Promise<void>;
  onDeleteAccount: () => Promise<void>;
}

export function SettingsView({
  account,
  theme,
  onChangeTheme,
  onSignOut,
  onChangePassword,
  onUploadAvatar,
  onRemoveAvatar,
  onConnectDrive,
  onDisconnectDrive,
  onSavePreferences,
  onDeleteAccount,
}: SettingsViewProps) {
  const [activeSection, setActiveSection] = useState<SettingsSection>("account");
  const [driveActionLoading, setDriveActionLoading] = useState(false);
  const [githubStatus, setGithubStatus] = useState<GitHubConnectorStatus | null>(null);
  const [githubLoading, setGithubLoading] = useState(false);
  const [githubActionLoading, setGithubActionLoading] = useState(false);
  const [githubError, setGithubError] = useState<string | null>(null);
  const [notionStatus, setNotionStatus] = useState<NotionConnectorStatus | null>(null);
  const [notionLoading, setNotionLoading] = useState(false);
  const [notionActionLoading, setNotionActionLoading] = useState(false);
  const [notionError, setNotionError] = useState<string | null>(null);
  const [avatarLoading, setAvatarLoading] = useState(false);

  const loadGithubStatus = useCallback(async () => {
    setGithubLoading(true);
    setGithubError(null);
    try {
      const s = await getGitHubStatus();
      setGithubStatus(s);
    } catch (err) {
      setGithubError(err instanceof Error ? err.message : "Failed to load GitHub status.");
    } finally {
      setGithubLoading(false);
    }
  }, []);

  const loadNotionStatus = useCallback(async () => {
    setNotionLoading(true);
    setNotionError(null);
    try {
      const s = await getNotionStatus();
      setNotionStatus(s);
    } catch (err) {
      setNotionError(err instanceof Error ? err.message : "Failed to load Notion status.");
    } finally {
      setNotionLoading(false);
    }
  }, []);

  useEffect(() => {
    if (activeSection === "integrations") {
      void loadGithubStatus();
      void loadNotionStatus();
    }
  }, [activeSection, loadGithubStatus, loadNotionStatus]);

  const handleConnectNotion = async () => {
    setNotionActionLoading(true);
    setNotionError(null);
    try {
      const oauth = await getNotionOAuthUrl();
      window.location.href = oauth.auth_url;
    } catch (err) {
      setNotionError(err instanceof Error ? err.message : "Failed to connect Notion.");
      setNotionActionLoading(false);
    }
  };

  const handleDisconnectNotion = async () => {
    setNotionActionLoading(true);
    setNotionError(null);
    try {
      const next = await disconnectNotion();
      setNotionStatus(next);
    } catch (err) {
      setNotionError(err instanceof Error ? err.message : "Failed to disconnect Notion.");
    } finally {
      setNotionActionLoading(false);
    }
  };

  const handleConnectGithub = async () => {
    setGithubActionLoading(true);
    setGithubError(null);
    try {
      const oauth = await getGitHubOAuthUrl();
      window.location.href = oauth.auth_url;
    } catch (err) {
      setGithubError(err instanceof Error ? err.message : "Failed to connect GitHub.");
      setGithubActionLoading(false);
    }
  };

  const handleDisconnectGithub = async () => {
    setGithubActionLoading(true);
    setGithubError(null);
    try {
      const next = await disconnectGitHub();
      setGithubStatus(next);
    } catch (err) {
      setGithubError(err instanceof Error ? err.message : "Failed to disconnect GitHub.");
    } finally {
      setGithubActionLoading(false);
    }
  };
  const [avatarMsg, setAvatarMsg] = useState<string | null>(null);
  const avatarInputRef = useRef<HTMLInputElement>(null);
  const [currPw, setCurrPw] = useState("");
  const [newPw, setNewPw] = useState("");
  const [pwMsg, setPwMsg] = useState<string | null>(null);
  const [deleteConfirmText, setDeleteConfirmText] = useState("");
  const [showDeleteConfirm, setShowDeleteConfirm] = useState(false);

  const prefs = account.preferences;
  const {
    accentColor,
    hasManualPreference,
    applySystemTheme,
    setAccentColor,
    resetAccentColor,
  } = useTheme();

  const updatePref = <K extends keyof RagvionPreferences>(
    key: K,
    value: RagvionPreferences[K]
  ) => {
    onSavePreferences({ ...prefs, [key]: value });
  };

  const handlePasswordSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setPwMsg(null);
    try {
      await onChangePassword(currPw, newPw);
      setCurrPw("");
      setNewPw("");
      setPwMsg("Password changed successfully.");
    } catch (err: any) {
      setPwMsg(err.message || "Password change failed.");
    }
  };

  const navItems: Array<{
    id: SettingsSection;
    label: string;
    icon: React.ComponentType<{ className?: string }>;
  }> = [
    { id: "account", label: "Account", icon: User },
    { id: "appearance", label: "Appearance", icon: Palette },
    { id: "privacy", label: "Privacy & Guardrails", icon: Shield },
    { id: "integrations", label: "Integrations", icon: Plug },
  ];

  return (
    <div className="max-w-5xl w-full mx-auto px-3.5 sm:px-8 py-5 sm:py-8 md:py-10">
      <div className="mb-5 sm:mb-6 pb-3.5 sm:pb-4 border-b border-[var(--border-subtle)]">
        <h1 className="font-sans text-xl md:text-2xl font-semibold tracking-[-0.015em] text-ink m-0">
          Settings
        </h1>
      </div>

      <div className="flex flex-col md:flex-row gap-5 md:gap-10">
        {/* Claude-inspired Settings Navigation */}
        <nav
          aria-label="Settings sections"
          className="w-full md:w-[210px] shrink-0 grid grid-cols-2 sm:flex sm:flex-wrap md:flex-col gap-1.5 md:gap-1"
        >
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = activeSection === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveSection(item.id)}
                className={`h-9 px-2.5 sm:px-3 rounded-[8px] flex items-center gap-2 text-[12.5px] sm:text-[13.5px] min-w-0 transition-colors duration-[200ms] ease-[var(--motion-ease-out)] cursor-pointer text-left border ${
                  active
                    ? "bg-[var(--accent-subtle)] border-[var(--accent-border)] text-ink font-medium"
                    : "border-transparent text-secondary hover:text-ink hover:bg-[var(--surface-hover)]"
                }`}
              >
                <Icon className={`w-4 h-4 shrink-0 ${active ? "text-[var(--accent-primary)]" : ""}`} />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Right Main Settings Panel */}
        <div key={activeSection} className="ragvion-view-enter flex-1 min-w-0 space-y-6">
          {activeSection === "account" && (
            <div className="space-y-5 sm:space-y-6">
              <div>
                <h2 className="text-base font-semibold text-ink m-0">Profile &amp; Session</h2>
                <p className="text-xs text-muted mt-1 m-0">
                  Your authenticated identity scoping private Qdrant vectors and conversation history.
                </p>
              </div>

              <div className="paper-card rounded-2xl p-4 sm:p-5 space-y-4">
                <div className="flex items-center justify-between gap-3">
                  <div className="flex items-center gap-3 min-w-0">
                    <UserAvatar name={account.name} avatarUrl={account.avatar_url} size="md" />
                    <div className="min-w-0">
                      <div className="font-medium text-ink text-sm truncate">{account.name}</div>
                      <div className="text-xs text-secondary truncate">{account.email}</div>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={onSignOut}
                    className="h-8 sm:h-9 px-3 sm:px-3.5 rounded-lg border border-[var(--border-subtle)] hover:bg-[var(--surface-hover)] text-xs font-medium text-ink inline-flex items-center justify-center gap-1.5 sm:gap-2 cursor-pointer shrink-0"
                  >
                    <LogOut className="w-3.5 h-3.5" />
                    Log out
                  </button>
                </div>

                <div className="pt-3.5 border-t border-[var(--border-subtle)] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                  <div className="text-xs text-secondary">
                    <div className="font-medium text-ink">Profile photo</div>
                    {avatarMsg && <div className="text-xs text-red-500 mt-1">{avatarMsg}</div>}
                  </div>

                  <div className="flex items-center gap-2 shrink-0">
                    <input
                      ref={avatarInputRef}
                      type="file"
                      aria-label="Upload profile photo"
                      accept="image/png,image/jpeg,image/webp,image/gif"
                      className="hidden"
                      onChange={async (e) => {
                        const file = e.target.files?.[0];
                        e.target.value = "";
                        if (!file) return;
                        if (file.size > 5 * 1024 * 1024) {
                          setAvatarMsg("Image must be 5 MB or smaller.");
                          return;
                        }
                        setAvatarMsg(null);
                        setAvatarLoading(true);
                        try {
                          await onUploadAvatar(file);
                        } catch (err: any) {
                          setAvatarMsg(err?.message || "Failed to upload profile photo.");
                        } finally {
                          setAvatarLoading(false);
                        }
                      }}
                    />

                    <button
                      type="button"
                      disabled={avatarLoading}
                      onClick={() => avatarInputRef.current?.click()}
                      className="h-9 px-3.5 rounded-lg border border-[var(--border-subtle)] hover:bg-[var(--surface-hover)] text-xs font-medium text-ink inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                    >
                      {avatarLoading ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <Camera className="w-3.5 h-3.5" />
                      )}
                      {account.avatar_url ? "Update photo" : "Add photo"}
                    </button>

                    {account.avatar_url && (
                      <button
                        type="button"
                        disabled={avatarLoading}
                        onClick={async () => {
                          setAvatarMsg(null);
                          setAvatarLoading(true);
                          try {
                            await onRemoveAvatar();
                          } catch (err: any) {
                            setAvatarMsg(err?.message || "Failed to remove profile photo.");
                          } finally {
                            setAvatarLoading(false);
                          }
                        }}
                        className="h-9 px-3 rounded-lg border border-[var(--border-subtle)] hover:bg-red-500/10 hover:text-red-500 text-xs font-medium text-secondary inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                        Remove
                      </button>
                    )}
                  </div>
                </div>
              </div>

              {account.auth_provider === "email" && (
                <form onSubmit={handlePasswordSubmit} className="paper-card rounded-2xl p-5 space-y-3">
                  <div className="flex items-center gap-2 text-xs font-semibold text-ink">
                    <KeyRound className="w-3.5 h-3.5" />
                    Change Password
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <input
                      type="password"
                      required
                      aria-label="Current password"
                      placeholder="Current password"
                      value={currPw}
                      onChange={(e) => setCurrPw(e.target.value)}
                      className="h-9 px-3 rounded-lg bg-alabaster border border-[var(--border-subtle)] text-xs text-ink outline-none focus:border-ink/30"
                    />
                    <input
                      type="password"
                      required
                      minLength={8}
                      aria-label="New password (minimum 8 characters)"
                      placeholder="New password (min 8 chars)"
                      value={newPw}
                      onChange={(e) => setNewPw(e.target.value)}
                      className="h-9 px-3 rounded-lg bg-alabaster border border-[var(--border-subtle)] text-xs text-ink outline-none focus:border-ink/30"
                    />
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    {pwMsg ? <span className="ragvion-banner-enter text-xs text-secondary">{pwMsg}</span> : <span />}
                    <button
                      type="submit"
                      className="ragvion-btn ragvion-accent-btn h-9 px-4 rounded-lg text-xs font-medium cursor-pointer"
                    >
                      Update Password
                    </button>
                  </div>
                </form>
              )}

              <div className="rounded-2xl p-5 border border-red-500/25 bg-red-500/[0.04] space-y-3">
                <div className="flex items-center gap-2 text-red-500">
                  <AlertTriangle className="w-4 h-4" />
                  <h3 className="text-sm font-semibold m-0">Danger Zone</h3>
                </div>
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                  <div className="text-xs text-secondary">
                    Permanently deletes your account, conversations, and all indexed vectors.
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowDeleteConfirm((prev) => !prev)}
                    className="ragvion-btn h-9 px-3.5 rounded-lg bg-red-600 hover:bg-red-700 text-white text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer shrink-0"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    Delete Account
                  </button>
                </div>

                {showDeleteConfirm && (
                  <div className="pt-2 space-y-2.5 border-t border-red-500/20">
                    <p className="text-xs text-ink m-0">
                      Type <strong>DELETE</strong> below to confirm permanent erasure of{" "}
                      <span className="font-mono">{account.email}</span>:
                    </p>
                    <div className="flex flex-wrap gap-2">
                      <input
                        type="text"
                        aria-label="Type DELETE to confirm permanent account deletion"
                        value={deleteConfirmText}
                        onChange={(e) => setDeleteConfirmText(e.target.value)}
                        placeholder="Type DELETE"
                        className="h-9 px-3 rounded-lg bg-alabaster border border-[var(--border-subtle)] text-xs text-ink outline-none"
                      />
                      <button
                        type="button"
                        disabled={deleteConfirmText !== "DELETE"}
                        onClick={async () => {
                          await onDeleteAccount();
                          setShowDeleteConfirm(false);
                          setDeleteConfirmText("");
                        }}
                        className="h-9 px-4 rounded-lg bg-red-600 disabled:opacity-40 text-white text-xs font-medium cursor-pointer"
                      >
                        Confirm Permanent Delete
                      </button>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {activeSection === "appearance" && (
            <div className="space-y-6">
              <div>
                <h2 className="text-base font-semibold text-ink m-0">Appearance</h2>
                <p className="text-xs text-muted mt-1 m-0">
                  Choose your colour mode and personalise Ragvion&apos;s interactive accent colour.
                </p>
              </div>

              {/* Visual style: Colour mode */}
              <div className="paper-card rounded-2xl p-4 sm:p-5 space-y-3.5">
                <div>
                  <h3 className="text-sm font-semibold text-ink m-0">Visual style</h3>
                  <p className="text-xs text-muted mt-0.5 m-0">
                    Use dark or light surfaces, or follow your operating system setting.
                  </p>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                  <button
                    type="button"
                    onClick={() => onChangeTheme("dark")}
                    className={`p-3.5 rounded-xl border text-left transition cursor-pointer flex items-center justify-between gap-2 ${
                      hasManualPreference && theme === "dark"
                        ? "border-[var(--accent-border)] bg-[var(--accent-subtle)]"
                        : "border-[var(--border-subtle)] bg-paper hover:bg-[var(--surface-hover)]"
                    }`}
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      <div className="w-8 h-8 rounded-lg bg-[#141413] border border-[#343431] text-[#ECECE8] flex items-center justify-center shrink-0">
                        <Moon className="w-4 h-4" />
                      </div>
                      <div className="min-w-0">
                        <div className="text-sm font-medium text-ink">Dark</div>
                        <div className="text-[11px] text-muted truncate">Charcoal</div>
                      </div>
                    </div>
                    {hasManualPreference && theme === "dark" && (
                      <CheckCircle2 className="w-4 h-4 text-[var(--accent-primary)] shrink-0" />
                    )}
                  </button>

                  <button
                    type="button"
                    onClick={() => onChangeTheme("light")}
                    className={`p-3.5 rounded-xl border text-left transition cursor-pointer flex items-center justify-between gap-2 ${
                      hasManualPreference && theme === "light"
                        ? "border-[var(--accent-border)] bg-[var(--accent-subtle)]"
                        : "border-[var(--border-subtle)] bg-paper hover:bg-[var(--surface-hover)]"
                    }`}
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      <div className="w-8 h-8 rounded-lg bg-[#F6F6F4] border border-black/10 text-[#1B1B19] flex items-center justify-center shrink-0">
                        <Sun className="w-4 h-4" />
                      </div>
                      <div className="min-w-0">
                        <div className="text-sm font-medium text-ink">Light</div>
                        <div className="text-[11px] text-muted truncate">Alabaster</div>
                      </div>
                    </div>
                    {hasManualPreference && theme === "light" && (
                      <CheckCircle2 className="w-4 h-4 text-[var(--accent-primary)] shrink-0" />
                    )}
                  </button>

                  <button
                    type="button"
                    onClick={() => applySystemTheme()}
                    className={`p-3.5 rounded-xl border text-left transition cursor-pointer flex items-center justify-between gap-2 ${
                      !hasManualPreference
                        ? "border-[var(--accent-border)] bg-[var(--accent-subtle)]"
                        : "border-[var(--border-subtle)] bg-paper hover:bg-[var(--surface-hover)]"
                    }`}
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      <div className="w-8 h-8 rounded-lg overflow-hidden border border-[var(--border-subtle)] grid grid-cols-2 shrink-0">
                        <span className="bg-[#F6F6F4]" />
                        <span className="bg-[#141413]" />
                      </div>
                      <div className="min-w-0">
                        <div className="text-sm font-medium text-ink">System</div>
                        <div className="text-[11px] text-muted truncate">Match OS</div>
                      </div>
                    </div>
                    {!hasManualPreference && (
                      <CheckCircle2 className="w-4 h-4 text-[var(--accent-primary)] shrink-0" />
                    )}
                  </button>
                </div>
              </div>

              {/* Accent colour */}
              <div className="paper-card rounded-2xl p-4 sm:p-5 space-y-4">
                <AccentColorSelector
                  value={accentColor}
                  onChange={(hex) => {
                    setAccentColor(hex);
                  }}
                  onCommit={(hex) => {
                    const normalized = setAccentColor(hex);
                    if (account.signed_in) {
                      void updatePref("accent_color", normalized);
                    }
                  }}
                  onReset={() => {
                    resetAccentColor();
                    if (account.signed_in) {
                      void updatePref("accent_color", DEFAULT_ACCENT_COLOR);
                    }
                  }}
                />
              </div>

              {/* Advanced placeholder */}
              <div className="rounded-2xl border border-[var(--border-subtle)] bg-paper/50 px-4 py-3.5">
                <div className="text-xs font-medium text-secondary">Advanced</div>
                <p className="text-[11.5px] text-muted mt-0.5 m-0">
                  Semantic status colours (green success, red error, amber warning) always remain independent of your chosen accent colour.
                </p>
              </div>
            </div>
          )}

          {activeSection === "privacy" && (
            <div className="space-y-5">
              <div>
                <h2 className="text-base font-semibold text-ink m-0">Privacy &amp; Guardrails</h2>
                <p className="text-xs text-muted mt-1 m-0">
                  Control prompt safety, PII masking in telemetry traces, and A/B experiment routing.
                </p>
              </div>

              <div className="paper-card rounded-2xl p-4 sm:p-5 space-y-3">
                <div>
                  <div className="font-medium text-ink text-[13.5px]">Answer Knowledge &amp; Fallback Mode</div>
                  <div className="text-xs text-secondary mt-0.5">
                    Configure whether Ragvion falls back to clearly labeled general AI knowledge when uploaded documents lack evidence.
                  </div>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5" role="radiogroup" aria-label="Default Knowledge Mode">
                  {(
                    [
                      {
                        id: "hybrid_knowledge",
                        title: "Hybrid Knowledge Mode",
                        badge: "Default",
                        desc: "Searches documents first, then supplements with clearly labeled General AI knowledge if evidence is missing.",
                      },
                      {
                        id: "strict_document",
                        title: "Strict Document Mode",
                        badge: null,
                        desc: "Stays strictly document-grounded and returns Insufficient Evidence when files lack an answer.",
                      },
                      {
                        id: "general_ai",
                        title: "General AI Mode",
                        badge: null,
                        desc: "Answers directly from general model knowledge without searching uploaded files.",
                      },
                    ] as Array<{ id: KnowledgeMode; title: string; badge: string | null; desc: string }>
                  ).map((opt) => {
                    const currentMode = prefs.knowledge_mode || "hybrid_knowledge";
                    const selected = currentMode === opt.id;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        role="radio"
                        aria-checked={selected}
                        onClick={() => updatePref("knowledge_mode", opt.id)}
                        className={`ragvion-card-interactive p-3 rounded-xl border text-left cursor-pointer flex flex-col gap-1 ${
                          selected
                            ? "border-[var(--accent-border)] bg-[var(--accent-subtle)]"
                            : "border-[var(--border-subtle)] bg-paper hover:bg-[var(--surface-hover)]"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-medium text-ink">{opt.title}</span>
                          {opt.badge && (
                            <span className="text-[10px] px-1.5 py-0.5 rounded bg-black/[0.06] dark:bg-white/[0.08] text-muted">
                              {opt.badge}
                            </span>
                          )}
                        </div>
                        <span className="text-[11px] text-secondary leading-snug">{opt.desc}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="paper-card rounded-2xl px-5 divide-y divide-[var(--border-subtle)] text-sm">
                {[
                  {
                    key: "enable_guardrails" as const,
                    icon: Shield,
                    title: "Prompt Injection & Output Guardrails",
                    desc: "Block jailbreaks, check retrieval relevance floors, and score hallucination risk.",
                  },
                  {
                    key: "mask_pii_in_traces" as const,
                    icon: EyeOff,
                    title: "PII Masking in Langfuse Traces",
                    desc: "Automatically redact emails, API keys, and phone numbers prior to telemetry export.",
                  },
                  {
                    key: "participate_ab_tests" as const,
                    icon: Activity,
                    title: "A/B Experiment Participation",
                    desc: "Allow deterministic consistent hashing between baseline & challenger pipelines.",
                  },
                ].map((item) => {
                  const Icon = item.icon;
                  const enabled = Boolean(prefs[item.key]);
                  return (
                    <div key={item.key} className="py-4 flex items-center justify-between gap-4">
                      <div className="flex items-start gap-3">
                        <Icon className="w-4 h-4 text-muted mt-1 shrink-0" />
                        <div>
                          <div className="font-medium text-ink text-[13.5px]">{item.title}</div>
                          <div className="text-xs text-secondary mt-0.5">{item.desc}</div>
                        </div>
                      </div>
                      <button
                        type="button"
                        role="switch"
                        aria-checked={enabled}
                        onClick={() => updatePref(item.key, !enabled)}
                        className={`w-11 h-6 rounded-full transition-colors duration-[200ms] ease-[var(--motion-ease-out)] p-0.5 cursor-pointer shrink-0 ${
                          enabled ? "bg-[var(--accent-primary)]" : "bg-stone"
                        }`}
                      >
                        <span
                          className={`block w-5 h-5 rounded-full bg-alabaster transition-transform duration-[200ms] ease-[var(--motion-ease-out)] ${
                            enabled ? "translate-x-5" : "translate-x-0"
                          }`}
                        />
                      </button>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {activeSection === "integrations" && (
            <div className="space-y-5">
              <div>
                <h2 className="text-base font-semibold text-ink m-0">Integrations</h2>
                <p className="text-xs text-muted mt-1 m-0">
                  Manage your per-user OAuth2 connectors for syncing external documents.
                </p>
              </div>

              <div className="paper-card rounded-2xl p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-3">
                    <GoogleDriveIcon className="w-6 h-6" />
                    <div>
                      <h3 className="text-sm font-semibold text-ink m-0">Google Drive</h3>
                      <p className="text-xs text-secondary mt-0.5 m-0">
                        Read-only OAuth2 connector scoped to your authorized Drive files.
                      </p>
                    </div>
                  </div>
                  <span
                    className={`text-xs font-medium px-2.5 py-0.5 rounded-full ${
                      account.google_drive.connected
                        ? "bg-emerald-500/15 text-emerald-500"
                        : account.google_drive.needs_reauth
                          ? "bg-amber-500/15 text-amber-400"
                          : "bg-stone text-muted"
                    }`}
                  >
                    {account.google_drive.connected
                      ? "Connected"
                      : account.google_drive.needs_reauth
                        ? "Re-auth Required"
                        : "Disconnected"}
                  </span>
                </div>

                {account.google_drive.connected ? (
                  <div className="p-3.5 rounded-xl bg-alabaster border border-[var(--border-subtle)] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div className="flex items-center gap-3 min-w-0">
                      {account.google_drive.avatar_url && (
                        <img
                          src={account.google_drive.avatar_url}
                          alt={account.google_drive.account_name || "Google Drive user"}
                          className="w-8 h-8 rounded-full object-cover border border-[var(--border-subtle)] shrink-0"
                        />
                      )}
                      <div className="text-xs space-y-0.5 min-w-0">
                        <div className="font-medium text-ink truncate">
                          {account.google_drive.account_name
                            ? `${account.google_drive.account_name} (${account.google_drive.account_email})`
                            : account.google_drive.account_email || "Google Drive OAuth Session"}
                        </div>
                        <div className="text-muted font-mono truncate">
                          Mode: {account.google_drive.mode}
                          {account.google_drive.indexed_count
                            ? ` · ${account.google_drive.indexed_count} indexed`
                            : ""}
                        </div>
                      </div>
                    </div>
                    <div className="flex flex-wrap items-center gap-2 shrink-0">
                      <button
                        type="button"
                        disabled={driveActionLoading}
                        onClick={async () => {
                          setDriveActionLoading(true);
                          try {
                            await onConnectDrive(true);
                          } finally {
                            setDriveActionLoading(false);
                          }
                        }}
                        className="h-9 px-3 rounded-lg border border-[var(--border-subtle)] hover:bg-[var(--surface-hover)] text-xs font-medium text-ink cursor-pointer disabled:opacity-50"
                      >
                        Switch Account
                      </button>
                      <button
                        type="button"
                        disabled={driveActionLoading}
                        onClick={async () => {
                          setDriveActionLoading(true);
                          try {
                            await onDisconnectDrive();
                          } finally {
                            setDriveActionLoading(false);
                          }
                        }}
                        className="h-9 px-3 rounded-lg border border-[var(--border-subtle)] hover:bg-[var(--surface-hover)] text-xs font-medium text-ink inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                      >
                        <LogOut className="w-3.5 h-3.5" />
                        Disconnect
                      </button>
                    </div>
                  </div>
                ) : (
                  <div className="p-3.5 rounded-xl bg-alabaster border border-[var(--border-subtle)] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div className="text-xs text-secondary">
                      {account.google_drive.needs_reauth
                        ? "Your Google Drive authorization expired or was revoked."
                        : "Connect Google Drive to browse folders and import files into your workspace."}
                    </div>
                    <button
                      type="button"
                      disabled={driveActionLoading}
                      onClick={async () => {
                        setDriveActionLoading(true);
                        try {
                          await onConnectDrive(false);
                        } finally {
                          setDriveActionLoading(false);
                        }
                      }}
                      className="ragvion-accent-btn h-9 px-4 rounded-lg text-xs font-medium inline-flex items-center gap-2 shrink-0 cursor-pointer disabled:opacity-50"
                    >
                      <GoogleDriveIcon className="w-4 h-4" />
                      {account.google_drive.needs_reauth ? "Reconnect Google Drive" : "Connect Google Drive"}
                    </button>
                  </div>
                )}
              </div>

              <div className="paper-card rounded-2xl p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-3">
                    <GitHubMark className="w-6 h-6 text-ink" />
                    <div>
                      <h3 className="text-sm font-semibold text-ink m-0">GitHub</h3>
                      <p className="text-xs text-secondary mt-0.5 m-0">
                        GitHub App OAuth connector for READMEs, docs, and source files.
                      </p>
                    </div>
                  </div>
                  <span
                    className={`text-xs font-medium px-2.5 py-0.5 rounded-full ${
                      githubStatus?.connected
                        ? "bg-emerald-500/15 text-emerald-500"
                        : githubStatus?.needs_reauth
                          ? "bg-amber-500/15 text-amber-400"
                          : "bg-stone text-muted"
                    }`}
                  >
                    {githubLoading
                      ? "Checking…"
                      : githubStatus?.connected
                        ? "Connected"
                        : githubStatus?.needs_reauth
                          ? "Re-auth Required"
                          : "Disconnected"}
                  </span>
                </div>

                {githubError && (
                  <div className="text-xs text-red-600 dark:text-red-400">{githubError}</div>
                )}

                {githubStatus?.connected ? (
                  <div className="p-3.5 rounded-xl bg-alabaster border border-[var(--border-subtle)] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div className="flex items-center gap-3 min-w-0">
                      {githubStatus.avatar_url && (
                        <img
                          src={githubStatus.avatar_url}
                          alt={githubStatus.login || "GitHub user"}
                          className="w-8 h-8 rounded-full object-cover border border-[var(--border-subtle)] shrink-0"
                        />
                      )}
                      <div className="text-xs space-y-0.5 min-w-0">
                        <div className="font-medium text-ink truncate">
                          {githubStatus.name
                            ? `${githubStatus.name} (@${githubStatus.login || "github"})`
                            : githubStatus.login
                              ? `@${githubStatus.login}`
                              : "GitHub OAuth Session"}
                        </div>
                        <div className="text-muted font-mono truncate">
                          {githubStatus.selected_repo
                            ? `Repo: ${githubStatus.selected_repo}`
                            : `Mode: ${githubStatus.mode}`}
                          {githubStatus.indexed_count
                            ? ` · ${githubStatus.indexed_count} indexed`
                            : ""}
                        </div>
                      </div>
                    </div>
                    <div className="flex flex-wrap items-center gap-2 shrink-0">
                      <button
                        type="button"
                        disabled={githubActionLoading}
                        onClick={() => void handleDisconnectGithub()}
                        className="h-9 px-3 rounded-lg border border-[var(--border-subtle)] hover:bg-[var(--surface-hover)] text-xs font-medium text-ink inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                      >
                        {githubActionLoading ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        ) : (
                          <LogOut className="w-3.5 h-3.5" />
                        )}
                        Disconnect
                      </button>
                    </div>
                  </div>
                ) : (
                  <div className="p-3.5 rounded-xl bg-alabaster border border-[var(--border-subtle)] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div className="text-xs text-secondary">
                      {githubStatus?.needs_reauth
                        ? "Your GitHub authorization expired or was revoked."
                        : "Connect GitHub to browse repositories and sync files with incremental commit-SHA tracking."}
                    </div>
                    <button
                      type="button"
                      disabled={githubActionLoading || githubLoading}
                      onClick={() => void handleConnectGithub()}
                      className="ragvion-accent-btn h-9 px-4 rounded-lg text-xs font-medium inline-flex items-center gap-2 shrink-0 cursor-pointer disabled:opacity-50"
                    >
                      {githubActionLoading ? (
                        <Loader2 className="w-4 h-4 animate-spin" />
                      ) : (
                        <GitHubMark className="w-4 h-4" />
                      )}
                      {githubStatus?.needs_reauth ? "Reconnect GitHub" : "Connect GitHub"}
                    </button>
                  </div>
                )}
              </div>

              <div className="paper-card rounded-2xl p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-3">
                    <NotionMark className="w-6 h-6 text-ink" />
                    <div>
                      <h3 className="text-sm font-semibold text-ink m-0">Notion</h3>
                      <p className="text-xs text-secondary mt-0.5 m-0">
                        Public OAuth connector for syncing Notion pages and databases.
                      </p>
                    </div>
                  </div>
                  <span
                    className={`text-xs font-medium px-2.5 py-0.5 rounded-full ${
                      notionStatus?.connected
                        ? "bg-emerald-500/15 text-emerald-500"
                        : notionStatus?.needs_reauth
                          ? "bg-amber-500/15 text-amber-400"
                          : "bg-stone text-muted"
                    }`}
                  >
                    {notionLoading
                      ? "Checking…"
                      : notionStatus?.connected
                        ? "Connected"
                        : notionStatus?.needs_reauth
                          ? "Re-auth Required"
                          : "Disconnected"}
                  </span>
                </div>

                {notionError && (
                  <div className="text-xs text-red-600 dark:text-red-400">{notionError}</div>
                )}

                {notionStatus?.connected ? (
                  <div className="p-3.5 rounded-xl bg-alabaster border border-[var(--border-subtle)] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div className="flex items-center gap-3 min-w-0">
                      {notionStatus.workspace_icon &&
                      (notionStatus.workspace_icon.startsWith("https://") ||
                        notionStatus.workspace_icon.startsWith("http://")) ? (
                        <img
                          src={notionStatus.workspace_icon}
                          alt={notionStatus.workspace_name || "Notion workspace"}
                          className="w-8 h-8 rounded-full object-cover border border-[var(--border-subtle)] shrink-0"
                        />
                      ) : notionStatus.workspace_icon ? (
                        <span className="w-8 h-8 rounded-full bg-[var(--surface-stone)] border border-[var(--border-subtle)] flex items-center justify-center text-sm shrink-0">
                          {notionStatus.workspace_icon}
                        </span>
                      ) : null}
                      <div className="text-xs space-y-0.5 min-w-0">
                        <div className="font-medium text-ink truncate">
                          {notionStatus.workspace_name || "Notion Workspace"}
                          {notionStatus.owner_email ? ` (${notionStatus.owner_email})` : ""}
                        </div>
                        <div className="text-muted font-mono truncate">
                          Mode: {notionStatus.mode}
                          {notionStatus.indexed_count
                            ? ` · ${notionStatus.indexed_count} indexed`
                            : ""}
                        </div>
                      </div>
                    </div>
                    <div className="flex flex-wrap items-center gap-2 shrink-0">
                      <button
                        type="button"
                        disabled={notionActionLoading}
                        onClick={() => void handleDisconnectNotion()}
                        className="h-9 px-3 rounded-lg border border-[var(--border-subtle)] hover:bg-[var(--surface-hover)] text-xs font-medium text-ink inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                      >
                        {notionActionLoading ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        ) : (
                          <LogOut className="w-3.5 h-3.5" />
                        )}
                        Disconnect
                      </button>
                    </div>
                  </div>
                ) : (
                  <div className="p-3.5 rounded-xl bg-alabaster border border-[var(--border-subtle)] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div className="text-xs text-secondary">
                      {notionStatus?.needs_reauth
                        ? "Your Notion authorization expired or was revoked."
                        : "Connect Notion to select pages and databases and keep them synced with your workspace."}
                    </div>
                    <button
                      type="button"
                      disabled={notionActionLoading || notionLoading}
                      onClick={() => void handleConnectNotion()}
                      className="ragvion-accent-btn h-9 px-4 rounded-lg text-xs font-medium inline-flex items-center gap-2 shrink-0 cursor-pointer disabled:opacity-50"
                    >
                      {notionActionLoading ? (
                        <Loader2 className="w-4 h-4 animate-spin" />
                      ) : (
                        <NotionMark className="w-4 h-4" />
                      )}
                      {notionStatus?.needs_reauth ? "Reconnect Notion" : "Connect Notion"}
                    </button>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
