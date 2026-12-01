"use client";

import React, { Suspense, useEffect, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Loader2, CheckCircle2, AlertCircle } from "@/components/icons";
import { AuthShell } from "@/components/AuthShell";
import { authVerifyEmail } from "@/lib/api";

function VerifyEmailInner() {
  const params = useSearchParams();
  const initialToken = params.get("token") || "";
  const [token, setToken] = useState(initialToken);
  const [status, setStatus] = useState<"idle" | "loading" | "verified" | "error">(
    initialToken ? "loading" : "idle"
  );
  const [error, setError] = useState<string | null>(null);

  const verify = async (tok: string) => {
    setStatus("loading");
    setError(null);
    try {
      await authVerifyEmail(tok);
      setStatus("verified");
    } catch (err: any) {
      setStatus("error");
      setError(err.message || "Verification failed or token expired.");
    }
  };

  useEffect(() => {
    if (initialToken) {
      verify(initialToken);
    }
  }, [initialToken]);

  return (
    <AuthShell
      title="Email verification"
      subtitle="Confirm your email address to secure account recovery and notifications."
    >
      {status === "loading" && (
        <div className="py-6 flex flex-col items-center gap-3 text-sm text-muted">
          <Loader2 className="w-8 h-8 animate-spin text-ink" />
          <span>Verifying email token...</span>
        </div>
      )}

      {status === "verified" && (
        <div className="py-4 text-center space-y-4">
          <CheckCircle2 className="w-10 h-10 text-emerald-600 mx-auto" />
          <p className="text-sm text-ink m-0">Your email address is verified.</p>
          <Link
            href="/"
            className="w-full h-11 rounded-xl bg-obsidian text-alabaster text-sm font-semibold flex items-center justify-center"
          >
            Enter Ragvion Workspace
          </Link>
        </div>
      )}

      {(status === "idle" || status === "error") && (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            verify(token);
          }}
          className="space-y-4"
        >
          {error && (
            <div className="p-3.5 rounded-2xl bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-900/50 text-xs text-red-700 dark:text-red-300 flex items-start gap-2">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}
          <div>
            <label className="block text-xs font-medium text-muted mb-1.5">Verification Token</label>
            <input
              type="text"
              required
              value={token}
              onChange={(e) => setToken(e.target.value)}
              className="w-full h-11 px-3.5 rounded-xl bg-alabaster border border-black/10 dark:border-white/10 font-mono text-xs text-ink"
            />
          </div>
          <button
            type="submit"
            className="w-full h-11 rounded-xl bg-obsidian text-alabaster text-sm font-semibold cursor-pointer"
          >
            Verify Email
          </button>
        </form>
      )}
    </AuthShell>
  );
}

export default function VerifyEmailPage() {
  return (
    <Suspense fallback={<div className="p-10 text-center text-sm text-muted">Loading...</div>}>
      <VerifyEmailInner />
    </Suspense>
  );
}
