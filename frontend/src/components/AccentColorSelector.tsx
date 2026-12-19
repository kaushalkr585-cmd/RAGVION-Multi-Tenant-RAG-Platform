"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { Check, ChevronDown, RotateCcw } from "@/components/icons";
import {
  ACCENT_PRESETS,
  DEFAULT_ACCENT_COLOR,
  normalizeHexColor,
  resolvePresetForHex,
} from "@/lib/accent";
import { CustomAccentPickerPopover } from "./CustomAccentPickerPopover";

interface AccentColorSelectorProps {
  value: string;
  onChange: (hex: string) => void;
  onCommit?: (hex: string) => void;
  onReset: () => void;
}

export function AccentColorSelector({
  value,
  onChange,
  onCommit,
  onReset,
}: AccentColorSelectorProps) {
  const normalizedValue = normalizeHexColor(value) ?? DEFAULT_ACCENT_COLOR;
  const activePresetId = resolvePresetForHex(normalizedValue);

  const [menuOpen, setMenuOpen] = useState(false);
  const [pickerOpen, setPickerOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!menuOpen) return;
    const handlePointerDown = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMenuOpen(false);
    };
    document.addEventListener("mousedown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [menuOpen]);

  const activeLabel = useMemo(() => {
    if (activePresetId === "custom") return `Custom (${normalizedValue})`;
    const match = ACCENT_PRESETS.find((p) => p.id === activePresetId);
    return match ? match.label : "White";
  }, [activePresetId, normalizedValue]);

  const isDefault = normalizedValue === DEFAULT_ACCENT_COLOR;

  return (
    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
      <div className="min-w-0">
        <div className="text-[13.5px] font-medium text-ink">Accent Colour</div>
        <div className="text-xs text-muted mt-0.5">
          Applies to active navigation, primary actions, toggles, and focus highlights.
        </div>
      </div>

      <div className="flex items-center gap-2 shrink-0">
        <div ref={containerRef} className="relative">
          <button
            type="button"
            onClick={() => {
              setPickerOpen(false);
              setMenuOpen((prev) => !prev);
            }}
            aria-haspopup="listbox"
            aria-expanded={menuOpen}
            aria-label={`Accent colour: ${activeLabel}`}
            className="h-9 min-w-[188px] px-3 rounded-xl border border-[var(--border-subtle)] bg-paper hover:bg-[var(--surface-hover)] text-[13px] font-medium text-ink flex items-center justify-between gap-2.5 transition-colors cursor-pointer"
          >
            <span className="flex items-center gap-2.5 min-w-0">
              <span
                aria-hidden="true"
                className="w-3.5 h-3.5 rounded-full border border-black/20 dark:border-white/25 shrink-0"
                style={{ backgroundColor: normalizedValue }}
              />
              <span className="truncate">{activeLabel}</span>
            </span>
            <ChevronDown
              className={`w-3.5 h-3.5 text-muted shrink-0 transition-transform duration-150 ${
                menuOpen ? "rotate-180" : ""
              }`}
            />
          </button>

          {menuOpen && (
            <div
              role="listbox"
              aria-label="Accent colour presets"
              className="absolute left-0 sm:left-auto sm:right-0 mt-2 w-[min(15rem,calc(100vw-2rem))] sm:w-60 rounded-2xl border border-[var(--border-subtle)] bg-paper shadow-paper p-1.5 z-50 ragvion-section-reveal"
            >
              {ACCENT_PRESETS.map((preset) => {
                const selected = activePresetId === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    role="option"
                    aria-selected={selected}
                    onClick={() => {
                      setMenuOpen(false);
                      setPickerOpen(false);
                      onChange(preset.hex);
                      onCommit?.(preset.hex);
                    }}
                    className={`w-full px-2.5 py-2 rounded-xl flex items-center justify-between gap-2.5 text-left text-[13px] transition-colors cursor-pointer ${
                      selected
                        ? "bg-[var(--accent-subtle)] text-ink font-medium"
                        : "text-ink/90 hover:bg-[var(--surface-hover)]"
                    }`}
                  >
                    <span className="flex items-center gap-2.5 min-w-0">
                      <span
                        aria-hidden="true"
                        className="w-3.5 h-3.5 rounded-full border border-black/20 dark:border-white/25 shrink-0"
                        style={{ backgroundColor: preset.hex }}
                      />
                      <span className="truncate">
                        {preset.id === "white"
                          ? `Default — ${preset.label}`
                          : preset.label}
                      </span>
                    </span>
                    <span className="flex items-center gap-1.5 shrink-0">
                      <span className="font-mono text-[10.5px] text-muted hidden sm:inline">
                        {preset.hex}
                      </span>
                      {selected && (
                        <Check className="w-3.5 h-3.5 text-[var(--accent-primary)]" />
                      )}
                    </span>
                  </button>
                );
              })}

              <div className="my-1 border-t border-[var(--border-subtle)]" />

              <button
                type="button"
                role="option"
                aria-selected={activePresetId === "custom"}
                onClick={() => {
                  setMenuOpen(false);
                  setPickerOpen(true);
                }}
                className={`w-full px-2.5 py-2 rounded-xl flex items-center justify-between gap-2.5 text-left text-[13px] transition-colors cursor-pointer ${
                  activePresetId === "custom"
                    ? "bg-[var(--accent-subtle)] text-ink font-medium"
                    : "text-ink/90 hover:bg-[var(--surface-hover)]"
                }`}
              >
                <span className="flex items-center gap-2.5 min-w-0">
                  <span
                    aria-hidden="true"
                    className="w-3.5 h-3.5 rounded-full border border-black/20 dark:border-white/25 shrink-0"
                    style={{
                      background:
                        "conic-gradient(from 0deg, #B69A69, #6489B8, #6E9B7D, #C39A52, #C47B48, #F1F1F1, #B69A69)",
                    }}
                  />
                  <span>Custom...</span>
                </span>
                {activePresetId === "custom" && (
                  <Check className="w-3.5 h-3.5 text-[var(--accent-primary)] shrink-0" />
                )}
              </button>
            </div>
          )}

          {pickerOpen && (
            <CustomAccentPickerPopover
              value={normalizedValue}
              onChange={onChange}
              onCommit={onCommit}
              onReset={onReset}
              onClose={() => setPickerOpen(false)}
            />
          )}
        </div>

        {!isDefault && (
          <button
            type="button"
            onClick={() => {
              setPickerOpen(false);
              setMenuOpen(false);
              onReset();
            }}
            aria-label="Reset accent colour to White"
            title="Reset to default (White)"
            className="h-9 px-2.5 rounded-xl border border-[var(--border-subtle)] bg-paper hover:bg-[var(--surface-hover)] text-xs font-medium text-secondary hover:text-ink inline-flex items-center gap-1.5 transition-colors cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Reset</span>
          </button>
        )}
      </div>
    </div>
  );
}
