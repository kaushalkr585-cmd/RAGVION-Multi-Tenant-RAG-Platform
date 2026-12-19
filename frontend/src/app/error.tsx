"use client";

import React, { useEffect } from "react";

export default function AppRouteError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    console.error("[AppRouteError]", error);
  }, [error]);

  return (
    <div
      role="alert"
      className="min-h-screen flex items-center justify-center bg-alabaster text-ink p-6"
    >
      <div className="max-w-md w-full rounded-2xl border border-[var(--border-subtle)] bg-[var(--surface-card,white)] p-6 space-y-3 shadow-sm">
        <h1 className="text-base font-semibold m-0">Something went wrong</h1>
        <p className="text-xs text-secondary m-0 break-words">
          {error?.message || "An unexpected error occurred while rendering this view."}
        </p>
        <button
          type="button"
          onClick={() => reset()}
          className="h-9 px-4 rounded-lg bg-obsidian text-alabaster text-xs font-medium cursor-pointer"
        >
          Reload View
        </button>
      </div>
    </div>
  );
}
