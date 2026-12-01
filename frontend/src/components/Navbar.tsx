"use client";

import React, { useState } from "react";
import { LogOut, Menu, Moon, Settings, Sun, X } from "@/components/icons";
import { ActiveTab, RetrievalStrategy, ThemeMode, WorkspaceItem } from "@/lib/types";
import { AuthButtons } from "./AuthButtons";
import { RagvionLogo } from "./shared/RagvionLogo";

interface NavbarProps {
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
  documentCount: number;
  strategy?: RetrievalStrategy;
  isGuest: boolean;
  userName: string;
  userEmail: string;
  workspaces: WorkspaceItem[];
  activeWorkspaceId: string;
  onSelectWorkspace: (wsId: string) => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
  backendOnline?: boolean;
  onSignOut: () => Promise<void>;
}

export function Navbar({
  activeTab,
  onSelectTab,
  documentCount,
  isGuest,
  userName,
  userEmail,
  workspaces,
  activeWorkspaceId,
  onSelectWorkspace,
  theme,
  onToggleTheme,
  onSignOut,
}: NavbarProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const navItems: { id: ActiveTab; label: string }[] = [
    { id: "ask", label: "Ask" },
    { id: "documents", label: `Documents (${documentCount})` },
    { id: "eval", label: "Eval & Traces" },
    { id: "settings", label: "Settings" },
  ];

  const handleNav = (id: ActiveTab) => {
    onSelectTab(id);
    setMobileMenuOpen(false);
  };

  const nextParam = encodeURIComponent(`/?tab=${activeTab}`);

  return (
    <>
      <header className="shrink-0 sticky top-0 z-30 h-16 md:h-[72px] px-3 sm:px-6 md:px-10 flex items-center justify-between gap-2 border-b border-black/[0.06] dark:border-white/[0.08] bg-alabaster/85 backdrop-blur-md">
        <div className="hidden md:flex items-center gap-2.5 sm:gap-3 min-w-0">
          <button
            type="button"
            onClick={() => handleNav("ask")}
            className="flex items-center gap-2 sm:gap-2.5 cursor-pointer focus:outline-none group shrink-0"
          >
            <RagvionLogo showWordmark={false} size="sm" className="group-hover:scale-105 transition-transform" />
            <span className="font-serif text-xl sm:text-2xl tracking-[-0.015em] font-medium text-ink">
              Ragvion
            </span>
          </button>
        </div>

        <nav className="hidden md:flex items-center gap-6 lg:gap-7 text-[14px] font-medium" aria-label="Main navigation">
          {navItems.map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleNav(item.id)}
                className={`py-1 transition cursor-pointer whitespace-nowrap ${
                  active
                    ? "text-ink border-b-[1.5px] border-obsidian font-semibold"
                    : "text-muted hover:text-ink"
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>

        {/* Single Unified Right Utility & Auth Bar */}
        <div className="flex items-center gap-1.5 sm:gap-2.5 shrink-0">
          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={`Switch to ${theme === "light" ? "dark" : "light"} mode`}
            title={`Switch to ${theme === "light" ? "Dark" : "Light"} Mode`}
            className="w-8 h-8 sm:w-9 sm:h-9 rounded-full border border-black/10 dark:border-white/15 bg-paper hover:bg-stone text-ink flex items-center justify-center transition cursor-pointer shrink-0"
          >
            {theme === "light" ? <Moon className="w-4 h-4" /> : <Sun className="w-4 h-4" />}
          </button>

          {isGuest ? (
            <AuthButtons nextParam={nextParam} />
          ) : (
            <div className="hidden md:flex items-center gap-2">
              <button
                type="button"
                onClick={() => handleNav("settings")}
                aria-label="Open settings"
                title="Account & Settings"
                className={`w-9 h-9 rounded-full border flex items-center justify-center transition cursor-pointer ${
                  activeTab === "settings"
                    ? "bg-obsidian text-alabaster border-obsidian"
                    : "border-black/10 dark:border-white/15 bg-paper hover:bg-stone text-ink"
                }`}
              >
                <Settings className="w-4 h-4" />
              </button>

              <button
                type="button"
                onClick={() => handleNav("settings")}
                title={`${userName} (${userEmail})`}
                className="w-8 h-8 rounded-full bg-obsidian text-alabaster text-xs font-semibold flex items-center justify-center uppercase cursor-pointer"
              >
                {userName.slice(0, 1) || "R"}
              </button>

              <button
                type="button"
                onClick={onSignOut}
                title="Sign Out"
                aria-label="Sign Out"
                className="h-9 px-3 rounded-full border border-black/10 dark:border-white/15 bg-paper hover:bg-stone text-xs font-medium text-ink inline-flex items-center gap-1.5 cursor-pointer"
              >
                <LogOut className="w-3.5 h-3.5" />
                <span className="hidden lg:inline">Sign Out</span>
              </button>
            </div>
          )}

          <button
            type="button"
            aria-label={mobileMenuOpen ? "Close menu" : "Open menu"}
            aria-expanded={mobileMenuOpen}
            onClick={() => setMobileMenuOpen((prev) => !prev)}
            className="md:hidden w-9 h-9 rounded-xl flex items-center justify-center hover:bg-black/5 dark:hover:bg-white/10 text-ink shrink-0 cursor-pointer"
          >
            {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>
      </header>

      {mobileMenuOpen && (
        <div className="fixed inset-x-0 top-16 bottom-0 z-40 bg-alabaster/95 backdrop-blur-lg p-6 flex flex-col justify-between md:hidden">
          <div className="space-y-2">
            {!isGuest && workspaces.length > 0 && (
              <select
                value={activeWorkspaceId}
                onChange={(e) => onSelectWorkspace(e.target.value)}
                className="w-full h-11 px-3 rounded-xl bg-paper border border-black/10 dark:border-white/10 text-sm text-ink mb-2"
              >
                {workspaces.map((ws) => (
                  <option key={ws.id} value={ws.id}>
                    Workspace: {ws.name}
                  </option>
                ))}
              </select>
            )}

            {navItems.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNav(item.id)}
                  className={`w-full h-14 px-4 rounded-2xl text-left text-base font-medium flex items-center justify-between transition ${
                    active ? "bg-obsidian text-alabaster" : "bg-paper border border-black/8 dark:border-white/10 text-ink"
                  }`}
                >
                  <span>{item.label}</span>
                  <span className="text-xs opacity-60">&rarr;</span>
                </button>
              );
            })}
          </div>

          {isGuest ? (
            <div className="paper-card rounded-2xl p-4 flex items-center justify-between gap-2 text-xs">
              <div>
                <div className="font-semibold text-ink">Guest Mode</div>
                <div className="text-muted">Ephemeral session (no history saved)</div>
              </div>
              <span className="text-[11px] font-mono px-2.5 py-1 rounded-full bg-stone text-muted">
                Temporary
              </span>
            </div>
          ) : (
            <div className="paper-card rounded-2xl p-4 flex items-center justify-between text-xs">
              <div className="min-w-0">
                <div className="font-semibold text-ink truncate">{userName}</div>
                <div className="text-muted truncate">{userEmail}</div>
              </div>
              <button
                type="button"
                onClick={onSignOut}
                className="px-3 py-2 rounded-xl bg-stone text-ink font-medium inline-flex items-center gap-1.5 cursor-pointer"
              >
                <LogOut className="w-3.5 h-3.5" />
                Sign Out
              </button>
            </div>
          )}
        </div>
      )}
    </>
  );
}
