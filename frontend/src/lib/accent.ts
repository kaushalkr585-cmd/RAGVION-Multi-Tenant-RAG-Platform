import type { ThemeMode } from "./types";

export const ACCENT_STORAGE_KEY = "ragvion-accent";
export const DEFAULT_ACCENT_COLOR = "#F1F1F1";

export type AccentPresetId =
  | "champagne"
  | "blue"
  | "green"
  | "amber"
  | "orange"
  | "silver"
  | "white";

export interface AccentPreset {
  id: AccentPresetId;
  label: string;
  description: string;
  hex: string;
}

export const ACCENT_PRESETS: readonly AccentPreset[] = [
  {
    id: "white",
    label: "White",
    description: "Default",
    hex: "#F1F1F1",
  },
  {
    id: "champagne",
    label: "Champagne Gold",
    description: "Warm gold",
    hex: "#B69A69",
  },
  {
    id: "blue",
    label: "Blue",
    description: "Slate blue",
    hex: "#6489B8",
  },
  {
    id: "green",
    label: "Green",
    description: "Sage green",
    hex: "#6E9B7D",
  },
  {
    id: "amber",
    label: "Amber",
    description: "Warm amber",
    hex: "#C39A52",
  },
  {
    id: "orange",
    label: "Orange",
    description: "Terracotta",
    hex: "#C47B48",
  },
  {
    id: "silver",
    label: "Silver",
    description: "Neutral metallic",
    hex: "#A9ADB0",
  },
] as const;

export interface AccentTokens {
  primary: string;
  hover: string;
  foreground: string;
  subtle: string;
  subtleHover: string;
  border: string;
  focusRing: string;
  ambientPrimary: string;
  ambientBronze: string;
  ambientSecondary: string;
}

const HEX_COLOR_RE = /^#[0-9A-F]{6}$/;

export function normalizeHexColor(value: unknown): string | null {
  if (typeof value !== "string") return null;
  const trimmed = value.trim().toUpperCase();
  if (!trimmed) return null;
  const candidate = trimmed.startsWith("#") ? trimmed : `#${trimmed}`;
  if (!HEX_COLOR_RE.test(candidate)) return null;
  return candidate;
}

export function isValidHexColor(value: unknown): value is string {
  return normalizeHexColor(value) !== null;
}

export function resolvePresetForHex(hex: string): AccentPresetId | "custom" {
  const norm = normalizeHexColor(hex);
  if (!norm) return "white";
  const match = ACCENT_PRESETS.find((p) => p.hex === norm);
  return match ? match.id : "custom";
}

export interface RgbColor {
  r: number;
  g: number;
  b: number;
}

export interface HsvColor {
  h: number;
  s: number;
  v: number;
}

export function clampRgbChannel(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(255, Math.round(value)));
}

export function hexToRgb(hex: string): RgbColor {
  const normalized = normalizeHexColor(hex) ?? DEFAULT_ACCENT_COLOR;
  const clean = normalized.replace("#", "");
  return {
    r: parseInt(clean.slice(0, 2), 16),
    g: parseInt(clean.slice(2, 4), 16),
    b: parseInt(clean.slice(4, 6), 16),
  };
}

export function rgbToHex(r: number, g: number, b: number): string {
  return `#${clampRgbChannel(r).toString(16).padStart(2, "0")}${clampRgbChannel(g)
    .toString(16)
    .padStart(2, "0")}${clampRgbChannel(b).toString(16).padStart(2, "0")}`.toUpperCase();
}

export function rgbToHsv(r: number, g: number, b: number): HsvColor {
  const rn = clampRgbChannel(r) / 255;
  const gn = clampRgbChannel(g) / 255;
  const bn = clampRgbChannel(b) / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const delta = max - min;

  let h = 0;
  if (delta > 0) {
    if (max === rn) {
      h = 60 * (((gn - bn) / delta) % 6);
    } else if (max === gn) {
      h = 60 * ((bn - rn) / delta + 2);
    } else {
      h = 60 * ((rn - gn) / delta + 4);
    }
  }
  if (h < 0) h += 360;

  const s = max === 0 ? 0 : (delta / max) * 100;
  const v = max * 100;
  return {
    h: Math.round(h * 10) / 10,
    s: Math.round(s * 10) / 10,
    v: Math.round(v * 10) / 10,
  };
}

export function hsvToRgb(h: number, s: number, v: number): RgbColor {
  const hn = ((h % 360) + 360) % 360;
  const sn = Math.max(0, Math.min(100, s)) / 100;
  const vn = Math.max(0, Math.min(100, v)) / 100;

  const c = vn * sn;
  const x = c * (1 - Math.abs(((hn / 60) % 2) - 1));
  const m = vn - c;

  let rp = 0;
  let gp = 0;
  let bp = 0;
  if (hn < 60) {
    rp = c; gp = x; bp = 0;
  } else if (hn < 120) {
    rp = x; gp = c; bp = 0;
  } else if (hn < 180) {
    rp = 0; gp = c; bp = x;
  } else if (hn < 240) {
    rp = 0; gp = x; bp = c;
  } else if (hn < 300) {
    rp = x; gp = 0; bp = c;
  } else {
    rp = c; gp = 0; bp = x;
  }

  return {
    r: clampRgbChannel((rp + m) * 255),
    g: clampRgbChannel((gp + m) * 255),
    b: clampRgbChannel((bp + m) * 255),
  };
}

export function hexToHsv(hex: string): HsvColor {
  const { r, g, b } = hexToRgb(hex);
  return rgbToHsv(r, g, b);
}

export function hsvToHex(h: number, s: number, v: number): string {
  const { r, g, b } = hsvToRgb(h, s, v);
  return rgbToHex(r, g, b);
}

function mixRgb(
  base: { r: number; g: number; b: number },
  target: { r: number; g: number; b: number },
  ratio: number
): string {
  return rgbToHex(
    base.r + (target.r - base.r) * ratio,
    base.g + (target.g - base.g) * ratio,
    base.b + (target.b - base.b) * ratio
  );
}

/** WCAG 2.1 relative luminance for readable button text/icon contrast. */
function relativeLuminance(rgb: { r: number; g: number; b: number }): number {
  const toLinear = (c: number) => {
    const s = c / 255;
    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  };
  return 0.2126 * toLinear(rgb.r) + 0.7152 * toLinear(rgb.g) + 0.0722 * toLinear(rgb.b);
}

export function deriveAccentTokens(
  rawHex: string,
  mode: ThemeMode = "dark"
): AccentTokens {
  const primary = normalizeHexColor(rawHex) ?? DEFAULT_ACCENT_COLOR;
  const rgb = hexToRgb(primary);
  const lum = relativeLuminance(rgb);

  // Dark text on bright accents (White, Silver, Champagne, Amber, bright customs);
  // crisp white text on darker accents (deep blue, deep green, dark customs).
  const foreground = lum > 0.34 ? "#141413" : "#FFFFFF";
  const hover =
    mode === "dark"
      ? mixRgb(rgb, { r: 255, g: 255, b: 255 }, lum > 0.85 ? -0.1 : 0.14)
      : mixRgb(rgb, { r: 20, g: 20, b: 19 }, 0.14);

  const subtleAlpha = mode === "dark" ? 0.15 : 0.14;
  const subtleHoverAlpha = mode === "dark" ? 0.24 : 0.21;
  const borderAlpha = mode === "dark" ? 0.45 : 0.5;
  const focusAlpha = mode === "dark" ? 0.38 : 0.35;

  // Ambient glow layers: high-luminance monochrome accents (White/Silver) use
  // quieter alpha so obsidian stays deep rather than turning hazy grey.
  const bronzeHex = mixRgb(rgb, { r: 13, g: 13, b: 13 }, 0.32);
  const secondaryHex = mixRgb(rgb, { r: 13, g: 13, b: 13 }, 0.48);
  const bRgb = hexToRgb(bronzeHex);
  const sRgb = hexToRgb(secondaryHex);
  const isNeutralBright = lum > 0.45 && Math.max(rgb.r, rgb.g, rgb.b) - Math.min(rgb.r, rgb.g, rgb.b) < 28;
  const ambPrimaryAlpha = mode === "dark" ? (isNeutralBright ? 0.11 : 0.24) : 0.06;
  const ambBronzeAlpha = mode === "dark" ? (isNeutralBright ? 0.065 : 0.14) : 0.04;
  const ambSecondaryAlpha = mode === "dark" ? (isNeutralBright ? 0.035 : 0.085) : 0.025;

  return {
    primary,
    hover,
    foreground,
    subtle: `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${subtleAlpha})`,
    subtleHover: `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${subtleHoverAlpha})`,
    border: `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${borderAlpha})`,
    focusRing: `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${focusAlpha})`,
    ambientPrimary: `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${ambPrimaryAlpha})`,
    ambientBronze: `rgba(${bRgb.r}, ${bRgb.g}, ${bRgb.b}, ${ambBronzeAlpha})`,
    ambientSecondary: `rgba(${sRgb.r}, ${sRgb.g}, ${sRgb.b}, ${ambSecondaryAlpha})`,
  };
}

export function readStoredAccent(
  storage?: Pick<Storage, "getItem"> | null
): string | null {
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
    return normalizeHexColor(store.getItem(ACCENT_STORAGE_KEY));
  } catch {
    return null;
  }
}

export function persistAccent(
  hex: string,
  storage?: Pick<Storage, "setItem"> | null
): string {
  const normalized = normalizeHexColor(hex) ?? DEFAULT_ACCENT_COLOR;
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
  if (!store) return normalized;
  try {
    store.setItem(ACCENT_STORAGE_KEY, normalized);
  } catch {
    // Ignore storage quota or private-browsing errors
  }
  return normalized;
}

export function applyAccentToDocument(
  rawHex: string,
  mode: ThemeMode = "dark",
  doc?: Document | null
): AccentTokens {
  const tokens = deriveAccentTokens(rawHex, mode);
  const targetDoc = doc ?? (typeof document !== "undefined" ? document : null);
  const root = targetDoc?.documentElement;
  if (!root || !root.style) return tokens;

  root.style.setProperty("--accent-primary", tokens.primary);
  root.style.setProperty("--accent-hover", tokens.hover);
  root.style.setProperty("--accent-foreground", tokens.foreground);
  root.style.setProperty("--accent-subtle", tokens.subtle);
  root.style.setProperty("--accent-subtle-hover", tokens.subtleHover);
  root.style.setProperty("--accent-border", tokens.border);
  root.style.setProperty("--accent-focus-ring", tokens.focusRing);
  root.style.setProperty("--ambient-primary", tokens.ambientPrimary);
  root.style.setProperty("--ambient-bronze", tokens.ambientBronze);
  root.style.setProperty("--ambient-secondary", tokens.ambientSecondary);
  if (root.dataset) {
    root.dataset.accent = resolvePresetForHex(tokens.primary);
  }
  return tokens;
}

/**
 * Synchronous pre-paint script injected into `<head>` right after THEME_INIT_SCRIPT
 * so custom accent colours render on frame 1 with zero flash of default gold.
 */
export const ACCENT_INIT_SCRIPT = `(function(){try{var raw=localStorage.getItem('${ACCENT_STORAGE_KEY}');if(!raw||!/^#[0-9a-fA-F]{6}$/.test(raw.trim())){raw='${DEFAULT_ACCENT_COLOR}';}var h=raw.trim().toUpperCase();var r=parseInt(h.slice(1,3),16),g=parseInt(h.slice(3,5),16),b=parseInt(h.slice(5,7),16);var root=document.documentElement;var dark=root.classList.contains('dark');var lin=function(c){var s=c/255;return s<=0.03928?s/12.92:Math.pow((s+0.055)/1.055,2.4);};var lum=0.2126*lin(r)+0.7152*lin(g)+0.0722*lin(b);var fg=lum>0.34?'#141413':'#FFFFFF';var nb=lum>0.45&&(Math.max(r,g,b)-Math.min(r,g,b)<28);var mx=function(c,t,p){return Math.round(c+(t-c)*p);};var br=mx(r,13,0.32),bg=mx(g,13,0.32),bb=mx(b,13,0.32);var sr=mx(r,13,0.48),sg=mx(g,13,0.48),sb=mx(b,13,0.48);root.style.setProperty('--accent-primary',h);root.style.setProperty('--accent-foreground',fg);root.style.setProperty('--accent-subtle','rgba('+r+','+g+','+b+','+(dark?0.15:0.14)+')');root.style.setProperty('--accent-subtle-hover','rgba('+r+','+g+','+b+','+(dark?0.24:0.21)+')');root.style.setProperty('--accent-border','rgba('+r+','+g+','+b+','+(dark?0.45:0.5)+')');root.style.setProperty('--accent-focus-ring','rgba('+r+','+g+','+b+','+(dark?0.38:0.35)+')');root.style.setProperty('--ambient-primary','rgba('+r+','+g+','+b+','+(dark?(nb?0.11:0.24):0.06)+')');root.style.setProperty('--ambient-bronze','rgba('+br+','+bg+','+bb+','+(dark?(nb?0.065:0.14):0.04)+')');root.style.setProperty('--ambient-secondary','rgba('+sr+','+sg+','+sb+','+(dark?(nb?0.035:0.085):0.025)+')');}catch(e){}})();`;
