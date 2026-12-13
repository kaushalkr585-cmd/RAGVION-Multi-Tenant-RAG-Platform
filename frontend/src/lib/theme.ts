import type { RagvionPreferences, ThemeMode } from "./types";

export const THEME_STORAGE_KEY = "ragvion-theme";
export const LEGACY_THEME_STORAGE_KEY = "ragvion_theme";
export const COLOR_SCHEME_MEDIA_QUERY = "(prefers-color-scheme: dark)";

export type ThemeSource = "manual" | "system";

export type StorageLike = Pick<Storage, "getItem" | "setItem">;

/**
 * Synchronous pre-paint bootstrap script injected into `<head>`.
 * Resolves theme in strict precedence BEFORE first paint:
 *   1. Explicit user preference (`ragvion-theme`, migrating legacy `ragvion_theme`).
 *   2. Operating system `prefers-color-scheme` ONLY when no manual preference exists.
 */
export const THEME_INIT_SCRIPT = `(function(){try{var p=localStorage.getItem('${THEME_STORAGE_KEY}');var l=localStorage.getItem('${LEGACY_THEME_STORAGE_KEY}');var t=(p==='dark'||p==='light')?p:((l==='dark'||l==='light')?l:null);if(!t){t=(typeof window.matchMedia==='function'&&window.matchMedia('${COLOR_SCHEME_MEDIA_QUERY}').matches)?'dark':'light';}else if(p!==t){try{localStorage.setItem('${THEME_STORAGE_KEY}',t);}catch(e){}}var r=document.documentElement;if(t==='dark'){r.classList.add('dark');}else{r.classList.remove('dark');}r.dataset.theme=t;}catch(e){}})();`;

export function isValidThemeMode(value: unknown): value is ThemeMode {
  return value === "dark" || value === "light";
}

function resolveStorage(storage?: Pick<Storage, "getItem"> | null): Pick<Storage, "getItem"> | null {
  if (storage !== undefined) return storage;
  if (typeof window === "undefined") return null;
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

/**
 * Read an explicit manual theme choice if one has been persisted.
 * Returns `null` when the user has never explicitly chosen a theme.
 */
export function readStoredManualTheme(storage?: Pick<Storage, "getItem"> | null): ThemeMode | null {
  const store = resolveStorage(storage);
  if (!store) return null;
  try {
    const canonical = store.getItem(THEME_STORAGE_KEY);
    if (isValidThemeMode(canonical)) return canonical;
    const legacy = store.getItem(LEGACY_THEME_STORAGE_KEY);
    if (isValidThemeMode(legacy)) return legacy;
  } catch {
    return null;
  }
  return null;
}

/**
 * Copy a pre-existing legacy `ragvion_theme` preference into the canonical
 * `ragvion-theme` key without writing anything if the user never picked one.
 */
export function migrateLegacyThemePreference(storage?: StorageLike | null): ThemeMode | null {
  const store =
    storage !== undefined
      ? storage
      : typeof window !== "undefined"
      ? (() => {
          try {
            return window.localStorage;
          } catch {
            return null;
          }
        })()
      : null;
  if (!store) return null;
  try {
    const canonical = store.getItem(THEME_STORAGE_KEY);
    if (isValidThemeMode(canonical)) return canonical;
    const legacy = store.getItem(LEGACY_THEME_STORAGE_KEY);
    if (isValidThemeMode(legacy)) {
      store.setItem(THEME_STORAGE_KEY, legacy);
      return legacy;
    }
  } catch {
    return null;
  }
  return null;
}

/**
 * Persist an explicit user theme selection to localStorage.
 * Mirrors to the legacy key for backward compatibility across tabs/scripts.
 */
export function persistManualTheme(
  mode: ThemeMode,
  storage?: Pick<Storage, "setItem"> | null
): void {
  const store =
    storage !== undefined
      ? storage
      : typeof window !== "undefined"
      ? (() => {
          try {
            return window.localStorage;
          } catch {
            return null;
          }
        })()
      : null;
  if (!store) return;
  try {
    store.setItem(THEME_STORAGE_KEY, mode);
    store.setItem(LEGACY_THEME_STORAGE_KEY, mode);
  } catch {
    // Ignore storage quota or private-browsing write errors
  }
}

export function detectSystemTheme(
  matchMediaFn?: ((query: string) => Pick<MediaQueryList, "matches">) | null
): ThemeMode {
  const mm =
    matchMediaFn !== undefined
      ? matchMediaFn
      : typeof window !== "undefined" && typeof window.matchMedia === "function"
      ? window.matchMedia.bind(window)
      : null;
  if (!mm) return "light";
  try {
    return mm(COLOR_SCHEME_MEDIA_QUERY).matches ? "dark" : "light";
  } catch {
    return "light";
  }
}

/**
 * Resolve active theme using strict precedence:
 *   manual localStorage choice > OS `prefers-color-scheme`.
 */
export function resolveActiveTheme(options?: {
  storage?: Pick<Storage, "getItem"> | null;
  matchMedia?: ((query: string) => Pick<MediaQueryList, "matches">) | null;
}): { theme: ThemeMode; source: ThemeSource } {
  const manual = readStoredManualTheme(options?.storage);
  if (manual) {
    return { theme: manual, source: "manual" };
  }
  return {
    theme: detectSystemTheme(options?.matchMedia),
    source: "system",
  };
}

let themeSwitchFrameA: number | null = null;
let themeSwitchFrameB: number | null = null;

function cancelScheduledThemeTransitionRestore(): void {
  if (typeof cancelAnimationFrame !== "function") return;
  if (themeSwitchFrameA !== null) {
    cancelAnimationFrame(themeSwitchFrameA);
    themeSwitchFrameA = null;
  }
  if (themeSwitchFrameB !== null) {
    cancelAnimationFrame(themeSwitchFrameB);
    themeSwitchFrameB = null;
  }
}

export function applyThemeToDocument(mode: ThemeMode, doc?: Document | null): void {
  const targetDoc = doc ?? (typeof document !== "undefined" ? document : null);
  const root = targetDoc?.documentElement;
  if (!root) return;

  const isCurrentlyDark = root.classList.contains("dark");
  const shouldBeDark = mode === "dark";

  if (isCurrentlyDark !== shouldBeDark) {
    cancelScheduledThemeTransitionRestore();
    // Suppress staggered CSS transitions on buttons/cards while CSS variables swap
    // so text colors and surface backgrounds always paint in the exact same frame.
    root.classList.add("theme-switching");
    if (shouldBeDark) {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
    if (root.dataset) {
      root.dataset.theme = mode;
    }
    try {
      const win = targetDoc?.defaultView;
      if (win && typeof win.getComputedStyle === "function") {
        void win.getComputedStyle(root).color;
      }
      if (typeof requestAnimationFrame === "function") {
        themeSwitchFrameA = requestAnimationFrame(() => {
          themeSwitchFrameA = null;
          themeSwitchFrameB = requestAnimationFrame(() => {
            themeSwitchFrameB = null;
            root.classList.remove("theme-switching");
          });
        });
      } else {
        root.classList.remove("theme-switching");
      }
    } catch {
      root.classList.remove("theme-switching");
    }
    return;
  }

  if (root.dataset && root.dataset.theme !== mode) {
    root.dataset.theme = mode;
  }
}

/**
 * Single-flight coalescing serializer for preference saves.
 * Prevents an older slow request (e.g. "light") from overtaking a newer click
 * (e.g. "dark") either in React state or on the database server.
 */
export function createPreferenceSaveQueue<TPrefs, TResult>(
  executor: (prefs: TPrefs, seq: number) => Promise<TResult>,
  onLatestResult?: (result: TResult, seq: number) => void
) {
  let latestSeq = 0;
  let running = false;
  let pending: { prefs: TPrefs; seq: number; resolvers: Array<{ resolve: (r: TResult) => void; reject: (e: unknown) => void }> } | null = null;
  let currentResolvers: Array<{ resolve: (r: TResult) => void; reject: (e: unknown) => void }> = [];

  async function drain(): Promise<void> {
    if (running) return;
    running = true;
    try {
      while (pending) {
        const batch = pending;
        pending = null;
        currentResolvers = batch.resolvers;
        try {
          const result = await executor(batch.prefs, batch.seq);
          if (batch.seq === latestSeq) {
            onLatestResult?.(result, batch.seq);
          }
          for (const { resolve } of currentResolvers) {
            resolve(result);
          }
        } catch (err) {
          for (const { reject } of currentResolvers) {
            reject(err);
          }
        } finally {
          currentResolvers = [];
        }
      }
    } finally {
      running = false;
    }
  }

  return {
    enqueue(prefs: TPrefs): Promise<TResult> {
      const seq = ++latestSeq;
      return new Promise<TResult>((resolve, reject) => {
        if (pending) {
          pending = {
            prefs,
            seq,
            resolvers: [...pending.resolvers, { resolve, reject }],
          };
        } else {
          pending = { prefs, seq, resolvers: [{ resolve, reject }] };
        }
        void drain();
      });
    },
    getLatestSeq(): number {
      return latestSeq;
    },
    reset(): void {
      latestSeq += 1;
      pending = null;
    },
  };
}

/**
 * Reconcile loaded backend account preferences with browser manual theme state.
 *
 * Rules:
 * 1. If a manual localStorage preference exists (`dark` or `light`), NEVER let
 *    backend `preferences.theme` (e.g. SQL default `"light"` or stale profile)
 *    overwrite the user's local choice. Also normalize account state and signal
 *    backend synchronization when the authenticated profile differs.
 * 2. If no manual preference exists locally and the authenticated profile has
 *    explicitly saved `"dark"` (non-default on backend), restore `"dark"` and
 *    persist it as the user's preference.
 * 3. Never let backend default `"light"` overwrite OS `prefers-color-scheme`
 *    when the user has never manually selected a theme.
 */
export function reconcileAccountTheme<
  T extends { signed_in?: boolean; preferences: { theme: ThemeMode } }
>(
  profile: T,
  options?: {
    storage?: Pick<Storage, "getItem"> | null;
  }
): {
  account: T;
  activeThemeOverride: ThemeMode | null;
  shouldSyncBackendTheme: ThemeMode | null;
} {
  const manual = readStoredManualTheme(options?.storage);
  if (manual) {
    const needsSync = Boolean(profile.signed_in && profile.preferences.theme !== manual);
    return {
      account:
        profile.preferences.theme === manual
          ? profile
          : {
              ...profile,
              preferences: {
                ...profile.preferences,
                theme: manual,
              },
            },
      activeThemeOverride: manual,
      shouldSyncBackendTheme: needsSync ? manual : null,
    };
  }

  if (profile.signed_in && profile.preferences.theme === "dark") {
    return {
      account: profile,
      activeThemeOverride: "dark",
      shouldSyncBackendTheme: null,
    };
  }

  return {
    account: profile,
    activeThemeOverride: null,
    shouldSyncBackendTheme: null,
  };
}

/**
 * Ensure non-theme preference updates (knowledge_mode, retrieval defaults,
 * guardrails, etc.) preserve the active manual theme rather than leaking stale
 * `account.preferences.theme` back into PostgreSQL or React state.
 */
export function mergeSavedPreferences(
  nextPrefs: RagvionPreferences,
  options?: {
    storage?: Pick<Storage, "getItem"> | null;
    explicitThemeUpdate?: boolean;
  }
): RagvionPreferences {
  if (options?.explicitThemeUpdate) {
    return nextPrefs;
  }
  const manual = readStoredManualTheme(options?.storage);
  if (manual && nextPrefs.theme !== manual) {
    return { ...nextPrefs, theme: manual };
  }
  return nextPrefs;
}
