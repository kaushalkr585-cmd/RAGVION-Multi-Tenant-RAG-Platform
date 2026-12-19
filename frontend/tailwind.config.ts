import type { Config } from "tailwindcss";

const config: Config = {
  darkMode: "class",
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        serif: [
          "'Anthropic Serif'",
          "'Newsreader'",
          "'Source Serif 4'",
          "Georgia",
          "serif",
        ],
        sans: [
          "'Anthropic Sans'",
          "'Instrument Sans'",
          "system-ui",
          "-apple-system",
          "BlinkMacSystemFont",
          "'Segoe UI'",
          "Roboto",
          "sans-serif",
        ],
        mono: [
          "'Anthropic Mono'",
          "'JetBrains Mono'",
          "ui-monospace",
          "SFMono-Regular",
          "Menlo",
          "Monaco",
          "Consolas",
          "monospace",
        ],
        display: [
          "'Anthropic Serif'",
          "'Newsreader'",
          "'Source Serif 4'",
          "Georgia",
          "serif",
        ],
      },
      colors: {
        alabaster: "var(--bg-alabaster)",
        sidebar: "var(--bg-sidebar)",
        paper: "var(--surface-paper)",
        stone: "var(--surface-stone)",
        ink: "var(--ink-primary)",
        secondary: "var(--ink-secondary)",
        muted: "var(--ink-muted)",
        obsidian: "var(--obsidian)",
        accent: {
          DEFAULT: "var(--accent-primary)",
          hover: "var(--accent-hover)",
          fg: "var(--accent-foreground)",
          subtle: "var(--accent-subtle)",
          border: "var(--accent-border)",
        },
      },
      boxShadow: {
        capsule:
          "0 24px 54px -14px rgba(24, 24, 22, 0.09), 0 6px 18px -6px rgba(24, 24, 22, 0.05), 0 0 0 1px rgba(24, 24, 22, 0.05)",
        paper: "0 8px 24px -8px rgba(24, 24, 22, 0.06)",
      },
    },
  },
  plugins: [],
};

export default config;
