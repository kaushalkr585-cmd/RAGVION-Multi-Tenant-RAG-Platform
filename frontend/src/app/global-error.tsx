"use client";

import React from "react";

export default function GlobalError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <html lang="en">
      <body className="min-h-screen flex items-center justify-center bg-neutral-950 text-neutral-100 p-6 font-sans">
        <div role="alert" className="max-w-md w-full rounded-2xl border border-neutral-800 bg-neutral-900 p-6 space-y-3">
          <h1 className="text-base font-semibold m-0">Application Recovery</h1>
          <p className="text-xs text-neutral-400 m-0 break-words">
            {error?.message || "Ragvion encountered an unexpected critical error."}
          </p>
          <button
            type="button"
            onClick={() => reset()}
            className="h-9 px-4 rounded-lg bg-white text-neutral-950 text-xs font-medium cursor-pointer"
          >
            Recover Session
          </button>
        </div>
      </body>
    </html>
  );
}
