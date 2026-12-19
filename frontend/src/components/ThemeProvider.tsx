"use client";

import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import {
  ACCENT_STORAGE_KEY,
  applyAccentToDocument,
  DEFAULT_ACCENT_COLOR,
  normalizeHexColor,
  persistAccent,
  readStoredAccent,
} from "@/lib/accent";
import {
  applyThemeToDocument,
  COLOR_SCHEME_MEDIA_QUERY,
  detectSystemTheme,
  LEGACY_THEME_STORAGE_KEY,
  migrateLegacyThemePreference,
  persistManualTheme,
  readStoredManualTheme,
  resolveActiveTheme,
  THEME_STORAGE_KEY,
} from "@/lib/theme";
import type { ThemeMode } from "@/lib/types";

interface ThemeContextValue {
  theme: ThemeMode;
  accentColor: string;
  hasManualPreference: boolean;
  isInitialized: boolean;
  setTheme: (mode: ThemeMode) => void;
  applySystemTheme: () => void;
  toggleTheme: () => void;
  setAccentColor: (hex: string) => string;
  resetAccentColor: () => void;
}

const ThemeContext = createContext<ThemeContextValue | null>(null);

export function ThemeProvider({ children }: { children: React.ReactNode }) {
  const [theme, setThemeState] = useState<ThemeMode>("dark");
  const [accentColor, setAccentColorState] = useState<string>(DEFAULT_ACCENT_COLOR);
  const [hasManualPreference, setHasManualPreference] = useState(false);
  const [isInitialized, setIsInitialized] = useState(false);

  useEffect(() => {
    migrateLegacyThemePreference();
    const resolved = resolveActiveTheme();
    const storedAccent = readStoredAccent() ?? DEFAULT_ACCENT_COLOR;
    applyThemeToDocument(resolved.theme);
    applyAccentToDocument(storedAccent, resolved.theme);
    setThemeState(resolved.theme);
    setAccentColorState(storedAccent);
    setHasManualPreference(resolved.source === "manual");
    setIsInitialized(true);

    const frame = requestAnimationFrame(() => {
      document.documentElement.classList.add("theme-ready");
    });

    const mediaQuery =
      typeof window.matchMedia === "function"
        ? window.matchMedia(COLOR_SCHEME_MEDIA_QUERY)
        : null;

    const handleSystemThemeChange = (event: MediaQueryListEvent) => {
      // Never override an explicit user selection when OS theme changes.
      if (readStoredManualTheme() !== null) return;
      const next: ThemeMode = event.matches ? "dark" : "light";
      applyThemeToDocument(next);
      applyAccentToDocument(readStoredAccent() ?? DEFAULT_ACCENT_COLOR, next);
      setThemeState(next);
      setHasManualPreference(false);
    };

    const handleStorageChange = (event: StorageEvent) => {
      if (
        event.key === null ||
        event.key === THEME_STORAGE_KEY ||
        event.key === LEGACY_THEME_STORAGE_KEY
      ) {
        const synced = resolveActiveTheme();
        applyThemeToDocument(synced.theme);
        applyAccentToDocument(readStoredAccent() ?? DEFAULT_ACCENT_COLOR, synced.theme);
        setThemeState(synced.theme);
        setHasManualPreference(synced.source === "manual");
      }
      if (event.key === null || event.key === ACCENT_STORAGE_KEY) {
        const nextAccent = readStoredAccent() ?? DEFAULT_ACCENT_COLOR;
        const activeTheme = resolveActiveTheme().theme;
        applyAccentToDocument(nextAccent, activeTheme);
        setAccentColorState(nextAccent);
      }
    };

    if (mediaQuery) {
      if (typeof mediaQuery.addEventListener === "function") {
        mediaQuery.addEventListener("change", handleSystemThemeChange);
      } else if (typeof mediaQuery.addListener === "function") {
        mediaQuery.addListener(handleSystemThemeChange);
      }
    }
    window.addEventListener("storage", handleStorageChange);

    return () => {
      cancelAnimationFrame(frame);
      if (mediaQuery) {
        if (typeof mediaQuery.removeEventListener === "function") {
          mediaQuery.removeEventListener("change", handleSystemThemeChange);
        } else if (typeof mediaQuery.removeListener === "function") {
          mediaQuery.removeListener(handleSystemThemeChange);
        }
      }
      window.removeEventListener("storage", handleStorageChange);
    };
  }, []);

  const setTheme = useCallback((mode: ThemeMode) => {
    persistManualTheme(mode);
    applyThemeToDocument(mode);
    applyAccentToDocument(readStoredAccent() ?? DEFAULT_ACCENT_COLOR, mode);
    setThemeState(mode);
    setHasManualPreference(true);
    setIsInitialized(true);
  }, []);

  const applySystemTheme = useCallback(() => {
    try {
      window.localStorage.removeItem(THEME_STORAGE_KEY);
      window.localStorage.removeItem(LEGACY_THEME_STORAGE_KEY);
    } catch {
      // ignore storage errors
    }
    const sys = detectSystemTheme();
    applyThemeToDocument(sys);
    applyAccentToDocument(readStoredAccent() ?? DEFAULT_ACCENT_COLOR, sys);
    setThemeState(sys);
    setHasManualPreference(false);
    setIsInitialized(true);
  }, []);

  const toggleTheme = useCallback(() => {
    const current = readStoredManualTheme() ?? resolveActiveTheme().theme;
    const next: ThemeMode = current === "dark" ? "light" : "dark";
    setTheme(next);
  }, [setTheme]);

  const setAccentColor = useCallback(
    (hex: string): string => {
      const normalized = normalizeHexColor(hex) ?? DEFAULT_ACCENT_COLOR;
      persistAccent(normalized);
      applyAccentToDocument(normalized, theme);
      setAccentColorState(normalized);
      return normalized;
    },
    [theme]
  );

  const resetAccentColor = useCallback(() => {
    persistAccent(DEFAULT_ACCENT_COLOR);
    applyAccentToDocument(DEFAULT_ACCENT_COLOR, theme);
    setAccentColorState(DEFAULT_ACCENT_COLOR);
  }, [theme]);

  const value = useMemo<ThemeContextValue>(
    () => ({
      theme,
      accentColor,
      hasManualPreference,
      isInitialized,
      setTheme,
      applySystemTheme,
      toggleTheme,
      setAccentColor,
      resetAccentColor,
    }),
    [
      theme,
      accentColor,
      hasManualPreference,
      isInitialized,
      setTheme,
      applySystemTheme,
      toggleTheme,
      setAccentColor,
      resetAccentColor,
    ]
  );

  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>;
}

export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext);
  if (!ctx) {
    throw new Error("useTheme must be used within a ThemeProvider");
  }
  return ctx;
}
