"use client";

import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import {
  applyThemeToDocument,
  COLOR_SCHEME_MEDIA_QUERY,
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
  hasManualPreference: boolean;
  isInitialized: boolean;
  setTheme: (mode: ThemeMode) => void;
  toggleTheme: () => void;
}

const ThemeContext = createContext<ThemeContextValue | null>(null);

export function ThemeProvider({ children }: { children: React.ReactNode }) {
  const [theme, setThemeState] = useState<ThemeMode>("light");
  const [hasManualPreference, setHasManualPreference] = useState(false);
  const [isInitialized, setIsInitialized] = useState(false);

  useEffect(() => {
    migrateLegacyThemePreference();
    const resolved = resolveActiveTheme();
    applyThemeToDocument(resolved.theme);
    setThemeState(resolved.theme);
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
      setThemeState(next);
      setHasManualPreference(false);
    };

    const handleStorageChange = (event: StorageEvent) => {
      if (
        event.key !== null &&
        event.key !== THEME_STORAGE_KEY &&
        event.key !== LEGACY_THEME_STORAGE_KEY
      ) {
        return;
      }
      const synced = resolveActiveTheme();
      applyThemeToDocument(synced.theme);
      setThemeState(synced.theme);
      setHasManualPreference(synced.source === "manual");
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
    setThemeState(mode);
    setHasManualPreference(true);
    setIsInitialized(true);
  }, []);

  const toggleTheme = useCallback(() => {
    const current = readStoredManualTheme() ?? resolveActiveTheme().theme;
    const next: ThemeMode = current === "dark" ? "light" : "dark";
    setTheme(next);
  }, [setTheme]);

  const value = useMemo<ThemeContextValue>(
    () => ({
      theme,
      hasManualPreference,
      isInitialized,
      setTheme,
      toggleTheme,
    }),
    [theme, hasManualPreference, isInitialized, setTheme, toggleTheme]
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
