"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { Check, ChevronDown, ChevronUp, Copy, RotateCcw, X } from "@/components/icons";
import {
  ACCENT_PRESETS,
  clampRgbChannel,
  DEFAULT_ACCENT_COLOR,
  hexToHsv,
  hexToRgb,
  hsvToHex,
  HsvColor,
  normalizeHexColor,
  rgbToHex,
  rgbToHsv,
} from "@/lib/accent";

interface CustomAccentPickerPopoverProps {
  value: string;
  onChange: (hex: string) => void;
  onCommit?: (hex: string) => void;
  onReset: () => void;
  onClose: () => void;
}

export function CustomAccentPickerPopover({
  value,
  onChange,
  onCommit,
  onReset,
  onClose,
}: CustomAccentPickerPopoverProps) {
  const normalizedValue = normalizeHexColor(value) ?? DEFAULT_ACCENT_COLOR;
  const [hsv, setHsv] = useState<HsvColor>(() => hexToHsv(normalizedValue));
  const [hexInput, setHexInput] = useState(normalizedValue);
  const [hexError, setHexError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [showRgb, setShowRgb] = useState(false);

  const panelRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLDivElement>(null);
  const hueRef = useRef<HTMLDivElement>(null);
  const latestHexRef = useRef(normalizedValue);
  const isDraggingRef = useRef<"canvas" | "hue" | null>(null);
  const externalSyncRef = useRef(normalizedValue);

  // Sync external updates (e.g. reset or another tab) without disturbing active hue at s=0/v=0
  useEffect(() => {
    if (normalizedValue !== externalSyncRef.current) {
      externalSyncRef.current = normalizedValue;
      latestHexRef.current = normalizedValue;
      setHexInput(normalizedValue);
      setHexError(null);
      if (isDraggingRef.current === null) {
        setHsv((prev) => {
          const next = hexToHsv(normalizedValue);
          // Preserve user's chosen hue when saturation or brightness hits zero
          if (next.s === 0 || next.v === 0) {
            return { ...next, h: prev.h };
          }
          return next;
        });
      }
    }
  }, [normalizedValue]);

  const emitColor = useCallback(
    (nextHex: string, commit = false) => {
      externalSyncRef.current = nextHex;
      latestHexRef.current = nextHex;
      setHexInput(nextHex);
      setHexError(null);
      onChange(nextHex);
      if (commit) {
        onCommit?.(nextHex);
      }
    },
    [onChange, onCommit]
  );

  // Close on Escape and outside click (never while dragging canvas/hue)
  useEffect(() => {
    const handlePointerDown = (e: MouseEvent) => {
      if (isDraggingRef.current !== null) return;
      if (panelRef.current && !panelRef.current.contains(e.target as Node)) {
        onCommit?.(latestHexRef.current);
        onClose();
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        onCommit?.(latestHexRef.current);
        onClose();
      }
    };
    document.addEventListener("mousedown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [onClose, onCommit]);

  const updateCanvasFromPointer = useCallback(
    (clientX: number, clientY: number, currentH: number) => {
      const el = canvasRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const s = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width)) * 100;
      const v = (1 - Math.max(0, Math.min(1, (clientY - rect.top) / rect.height))) * 100;
      const nextHsv: HsvColor = { h: currentH, s, v };
      setHsv(nextHsv);
      emitColor(hsvToHex(nextHsv.h, nextHsv.s, nextHsv.v), false);
    },
    [emitColor]
  );

  const updateHueFromPointer = useCallback(
    (clientX: number, currentS: number, currentV: number) => {
      const el = hueRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const h = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width)) * 360;
      const nextHsv: HsvColor = { h: h >= 360 ? 359.9 : h, s: currentS, v: currentV };
      setHsv(nextHsv);
      emitColor(hsvToHex(nextHsv.h, nextHsv.s, nextHsv.v), false);
    },
    [emitColor]
  );

  const handleHexChange = (raw: string) => {
    const cleaned = raw.trim().slice(0, 7);
    setHexInput(cleaned);
    if (!cleaned) {
      setHexError("Enter a 6-digit hex colour.");
      return;
    }
    const norm = normalizeHexColor(cleaned);
    if (norm) {
      const nextHsv = hexToHsv(norm);
      setHsv((prev) => ({
        ...nextHsv,
        h: nextHsv.s === 0 || nextHsv.v === 0 ? prev.h : nextHsv.h,
      }));
      emitColor(norm, false);
    } else {
      setHexError("Use #RRGGBB format.");
    }
  };

  const handleHexBlur = () => {
    const norm = normalizeHexColor(hexInput);
    if (norm) {
      emitColor(norm, true);
    } else {
      setHexInput(latestHexRef.current);
      setHexError(null);
    }
  };

  const rgb = hexToRgb(normalizedValue);

  const handleRgbChange = (channel: "r" | "g" | "b", rawVal: string) => {
    const parsed = rawVal === "" ? 0 : parseInt(rawVal, 10);
    if (Number.isNaN(parsed)) return;
    const nextRgb = { ...rgb, [channel]: clampRgbChannel(parsed) };
    const nextHex = rgbToHex(nextRgb.r, nextRgb.g, nextRgb.b);
    const nextHsv = rgbToHsv(nextRgb.r, nextRgb.g, nextRgb.b);
    setHsv((prev) => ({
      ...nextHsv,
      h: nextHsv.s === 0 || nextHsv.v === 0 ? prev.h : nextHsv.h,
    }));
    emitColor(nextHex, true);
  };

  const handleCopyHex = async () => {
    try {
      await navigator.clipboard.writeText(normalizedValue);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard API unavailable in restricted contexts
    }
  };

  const pureHueHex = hsvToHex(hsv.h, 100, 100);
  const isDefault = normalizedValue === DEFAULT_ACCENT_COLOR;

  return (
    <>
      {/* Subtle mobile backdrop */}
      <div
        aria-hidden="true"
        className="fixed inset-0 bg-black/50 backdrop-blur-[1px] z-[60] sm:hidden"
        onClick={() => {
          onCommit?.(latestHexRef.current);
          onClose();
        }}
      />

      <div
        ref={panelRef}
        role="dialog"
        aria-label="Custom Accent Colour"
        className="fixed inset-x-3 bottom-3 z-[70] sm:inset-auto sm:absolute sm:right-0 sm:top-full sm:mt-2 sm:w-[276px] rounded-2xl border border-[#333333] bg-[#1B1B1B] text-[#F1EEE7] shadow-[0_18px_48px_rgba(0,0,0,0.55)] p-3.5 space-y-3 ragvion-section-reveal"
      >
        {/* A. Compact Header */}
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <span
              aria-hidden="true"
              className="w-4 h-4 rounded-md border border-white/20 shrink-0"
              style={{ backgroundColor: normalizedValue }}
            />
            <span className="text-[12.5px] font-medium text-[#F1EEE7] truncate">
              Custom Accent
            </span>
            <span className="font-mono text-[10.5px] text-[#99958B] shrink-0">
              {normalizedValue}
            </span>
          </div>
          <button
            type="button"
            onClick={() => {
              onCommit?.(latestHexRef.current);
              onClose();
            }}
            aria-label="Close colour picker"
            className="w-6 h-6 rounded-lg text-[#99958B] hover:text-[#F1EEE7] hover:bg-[#2A2A2A] flex items-center justify-center transition-colors cursor-pointer shrink-0"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* B. Saturation & Brightness Canvas */}
        <div
          ref={canvasRef}
          role="application"
          aria-label="Saturation and brightness colour canvas"
          className="relative w-full h-[148px] rounded-xl overflow-hidden border border-[#333333] cursor-crosshair select-none touch-none"
          style={{ backgroundColor: pureHueHex }}
          onPointerDown={(e) => {
            e.preventDefault();
            isDraggingRef.current = "canvas";
            e.currentTarget.setPointerCapture(e.pointerId);
            updateCanvasFromPointer(e.clientX, e.clientY, hsv.h);
          }}
          onPointerMove={(e) => {
            if (isDraggingRef.current !== "canvas") return;
            updateCanvasFromPointer(e.clientX, e.clientY, hsv.h);
          }}
          onPointerUp={(e) => {
            if (isDraggingRef.current !== "canvas") return;
            isDraggingRef.current = null;
            if (e.currentTarget.hasPointerCapture(e.pointerId)) {
              e.currentTarget.releasePointerCapture(e.pointerId);
            }
            onCommit?.(latestHexRef.current);
          }}
        >
          <div
            aria-hidden="true"
            className="absolute inset-0"
            style={{ background: "linear-gradient(to right, #FFFFFF, rgba(255,255,255,0))" }}
          />
          <div
            aria-hidden="true"
            className="absolute inset-0"
            style={{ background: "linear-gradient(to top, #000000, rgba(0,0,0,0))" }}
          />
          <div
            aria-hidden="true"
            className="absolute w-4 h-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white shadow-[0_0_0_1px_rgba(0,0,0,0.45),0_2px_6px_rgba(0,0,0,0.45)] pointer-events-none"
            style={{
              left: `${hsv.s}%`,
              top: `${100 - hsv.v}%`,
              backgroundColor: normalizedValue,
            }}
          />
        </div>

        {/* C. Horizontal Hue Slider */}
        <div
          ref={hueRef}
          role="slider"
          tabIndex={0}
          aria-label="Hue"
          aria-valuemin={0}
          aria-valuemax={360}
          aria-valuenow={Math.round(hsv.h)}
          className="relative w-full h-3 rounded-full border border-[#333333] cursor-pointer select-none touch-none"
          style={{
            background:
              "linear-gradient(to right, #FF0000, #FFFF00, #00FF00, #00FFFF, #0000FF, #FF00FF, #FF0000)",
          }}
          onPointerDown={(e) => {
            e.preventDefault();
            isDraggingRef.current = "hue";
            e.currentTarget.setPointerCapture(e.pointerId);
            updateHueFromPointer(e.clientX, hsv.s, hsv.v);
          }}
          onPointerMove={(e) => {
            if (isDraggingRef.current !== "hue") return;
            updateHueFromPointer(e.clientX, hsv.s, hsv.v);
          }}
          onPointerUp={(e) => {
            if (isDraggingRef.current !== "hue") return;
            isDraggingRef.current = null;
            if (e.currentTarget.hasPointerCapture(e.pointerId)) {
              e.currentTarget.releasePointerCapture(e.pointerId);
            }
            onCommit?.(latestHexRef.current);
          }}
          onKeyDown={(e) => {
            const step = e.shiftKey ? 1 : 5;
            if (e.key === "ArrowRight" || e.key === "ArrowUp") {
              e.preventDefault();
              const nextH = (hsv.h + step) % 360;
              setHsv((prev) => ({ ...prev, h: nextH }));
              emitColor(hsvToHex(nextH, hsv.s, hsv.v), true);
            } else if (e.key === "ArrowLeft" || e.key === "ArrowDown") {
              e.preventDefault();
              const nextH = (hsv.h - step + 360) % 360;
              setHsv((prev) => ({ ...prev, h: nextH }));
              emitColor(hsvToHex(nextH, hsv.s, hsv.v), true);
            }
          }}
        >
          <div
            aria-hidden="true"
            className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-3.5 h-3.5 rounded-full border-2 border-white shadow-[0_0_0_1px_rgba(0,0,0,0.45)] pointer-events-none"
            style={{
              left: `${(hsv.h / 360) * 100}%`,
              backgroundColor: pureHueHex,
            }}
          />
        </div>

        {/* D. Compact Preset Swatches */}
        <div className="flex items-center justify-between gap-1.5 pt-0.5">
          {ACCENT_PRESETS.map((preset) => {
            const selected = normalizedValue === preset.hex;
            return (
              <button
                key={preset.id}
                type="button"
                title={`${preset.label} — ${preset.hex}`}
                aria-label={`${preset.label} (${preset.hex})`}
                aria-pressed={selected}
                onClick={() => {
                  const nextHsv = hexToHsv(preset.hex);
                  setHsv((prev) => ({
                    ...nextHsv,
                    h: nextHsv.s === 0 || nextHsv.v === 0 ? prev.h : nextHsv.h,
                  }));
                  emitColor(preset.hex, true);
                }}
                className={`w-7 h-7 rounded-lg transition-transform hover:scale-105 cursor-pointer flex items-center justify-center border ${
                  selected
                    ? "border-white ring-1 ring-white/40"
                    : "border-white/15 hover:border-white/40"
                }`}
                style={{ backgroundColor: preset.hex }}
              >
                {selected && (
                  <Check
                    className={`w-3.5 h-3.5 ${
                      preset.id === "white" || preset.id === "silver" || preset.id === "champagne" || preset.id === "amber"
                        ? "text-[#141413]"
                        : "text-white"
                    }`}
                  />
                )}
              </button>
            );
          })}
        </div>

        {/* E. HEX Input + Copy */}
        <div className="space-y-1">
          <div className="flex items-center gap-1.5">
            <label
              htmlFor="ragvion-popover-hex"
              className="text-[11px] font-medium text-[#99958B] tracking-wide uppercase shrink-0"
            >
              HEX
            </label>
            <div className="flex-1 flex items-center h-8 px-2.5 rounded-lg bg-[#222222] border border-[#333333] focus-within:border-[var(--accent-primary)] transition-colors">
              <span
                aria-hidden="true"
                className="w-3 h-3 rounded-sm border border-white/15 mr-2 shrink-0"
                style={{ backgroundColor: normalizedValue }}
              />
              <input
                id="ragvion-popover-hex"
                type="text"
                value={hexInput}
                onChange={(e) => handleHexChange(e.target.value)}
                onBlur={handleHexBlur}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    const norm = normalizeHexColor(hexInput);
                    if (norm) emitColor(norm, true);
                  }
                }}
                maxLength={7}
                aria-invalid={Boolean(hexError)}
                className="w-full bg-transparent border-0 outline-none font-mono text-[12px] text-[#F1EEE7] uppercase"
              />
            </div>
            <button
              type="button"
              onClick={handleCopyHex}
              title={copied ? "Copied!" : "Copy HEX"}
              aria-label="Copy HEX colour value"
              className="h-8 px-2.5 rounded-lg bg-[#222222] border border-[#333333] hover:bg-[#2A2A2A] text-[11px] font-medium text-[#F1EEE7] inline-flex items-center gap-1 transition-colors cursor-pointer shrink-0"
            >
              {copied ? (
                <Check className="w-3 h-3 text-emerald-400" />
              ) : (
                <Copy className="w-3 h-3 text-[#99958B]" />
              )}
              <span>{copied ? "Copied" : "Copy"}</span>
            </button>
          </div>
          {hexError && <p className="text-[11px] text-red-400 m-0 pl-8">{hexError}</p>}
        </div>

        {/* F. Collapsible Advanced RGB Controls + Reset */}
        <div className="pt-2 border-t border-[#2A2A2A] space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <button
              type="button"
              onClick={() => setShowRgb((prev) => !prev)}
              aria-expanded={showRgb}
              className="text-[11.5px] font-medium text-[#99958B] hover:text-[#F1EEE7] inline-flex items-center gap-1 transition-colors cursor-pointer"
            >
              <span>Advanced RGB</span>
              {showRgb ? (
                <ChevronUp className="w-3 h-3" />
              ) : (
                <ChevronDown className="w-3 h-3" />
              )}
            </button>

            <button
              type="button"
              disabled={isDefault}
              onClick={() => {
                setHsv(hexToHsv(DEFAULT_ACCENT_COLOR));
                externalSyncRef.current = DEFAULT_ACCENT_COLOR;
                latestHexRef.current = DEFAULT_ACCENT_COLOR;
                setHexInput(DEFAULT_ACCENT_COLOR);
                setHexError(null);
                onReset();
              }}
              className="text-[11.5px] font-medium text-[#99958B] hover:text-[#F1EEE7] disabled:opacity-40 disabled:cursor-default inline-flex items-center gap-1 transition-colors cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" />
              <span>Reset</span>
            </button>
          </div>

          {showRgb && (
            <div className="grid grid-cols-3 gap-2">
              {(["r", "g", "b"] as const).map((ch) => (
                <label key={ch} className="block space-y-1">
                  <span className="block text-[10px] font-medium uppercase tracking-wider text-[#99958B] text-center">
                    {ch}
                  </span>
                  <input
                    type="number"
                    min={0}
                    max={255}
                    value={rgb[ch]}
                    onChange={(e) => handleRgbChange(ch, e.target.value)}
                    className="w-full h-7 px-2 rounded-lg bg-[#222222] border border-[#333333] focus:border-[var(--accent-primary)] outline-none font-mono text-[11.5px] text-center text-[#F1EEE7] tabular-nums"
                  />
                </label>
              ))}
            </div>
          )}
        </div>
      </div>
    </>
  );
}
