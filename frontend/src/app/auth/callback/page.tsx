"use client";

import React, { Suspense, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Loader2, AlertCircle } from "@/components/icons";
import { AuthShell } from "@/components/AuthShell";
import { authGoogleCallback, completeDriveOAuthCallback } from "@/lib/api";

function parseOAuthStatePurpose(stateToken: string): "drive_connect" | "login" {
  try {
    const parts = stateToken.split(".");
    if (parts.length < 2) return "login";
    const base64 = parts[1].replace(/-/g, "+").replace(/_/g, "/");
    const padded = base64 + "=".repeat((4 - (base64.length % 4)) % 4);
    const decoded = JSON.parse(atob(padded));
    return decoded?.purpose === "drive_connect" ? "drive_connect" : "login";
  } catch {
    return "login";
  }
}

function GoogleCallbackInner() {
  const router = useRouter();
  const params = useSearchParams();
  const [error, setError] = useState<string | null>(null);
  const [purpose, setPurpose] = useState<"drive_connect" | "login">("login");
  const processedCallbackRef = useRef<string | null>(null);

  useEffect(() => {
    const code = params.get("code");
    const state = params.get("state");
    const errParam = params.get("error");

    const detectedPurpose = state ? parseOAuthStatePurpose(state) : "login";
    setPurpose(detectedPurpose);

    if (errParam) {
      setError(`Google authorization cancelled: ${errParam}`);
      return;
    }
    if (!code || !state) {
      setError("Missing OAuth authorization code or state parameter.");
      return;
    }

    // Google authorization codes are single-use. React Strict Mode can replay
    // effects in development, so make the exchange idempotent per code/state.
    const callbackKey = `${detectedPurpose}:${code}:${state}`;
    if (processedCallbackRef.current === callbackKey) return;
    processedCallbackRef.current = callbackKey;
    setError(null);

    if (detectedPurpose === "drive_connect") {
      completeDriveOAuthCallback(code, state)
        .then((res) => {
          const dest =
            res.redirect_to && res.redirect_to.startsWith("/")
              ? res.redirect_to
              : "/?tab=documents";
          router.replace(dest);
        })
        .catch((err: any) => {
          setError(err.message || "Google Drive connection verification failed.");
        });
      return;
    }

    authGoogleCallback(code, state)
      .then((res) => {
        const dest = res.redirect_to && res.redirect_to.startsWith("/") ? res.redirect_to : "/";
        router.replace(dest);
      })
      .catch((err: any) => {
        setError(err.message || "Google OAuth verification failed.");
      });
  }, [params, router]);

  const isDrive = purpose === "drive_connect";

  // Keep the OAuth callback as a silent transition during sign-in. The code
  // exchange and token storage still complete before redirecting into the app.
  if (!error && !isDrive) return null;

  return (
    <AuthShell
      title={isDrive ? "Connecting Google Drive" : "Signing you in"}
      subtitle={
        isDrive
          ? "Securing per-user Google Drive OAuth credentials with Ragvion..."
          : "Completing Google OAuth verification with Ragvion..."
      }
    >
      {error ? (
        <div className="space-y-4">
          <div className="p-3.5 rounded-2xl bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-900/50 text-xs text-red-700 dark:text-red-300 flex items-start gap-2">
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
          <Link
            href={isDrive ? "/?tab=documents" : "/auth?mode=login"}
            className="w-full h-11 rounded-xl bg-obsidian text-alabaster text-sm font-semibold flex items-center justify-center"
          >
            {isDrive ? "Return to Documents" : "Return to Sign In"}
          </Link>
        </div>
      ) : (
        <div className="py-8 flex flex-col items-center gap-3 text-sm text-muted">
          <Loader2 className="w-8 h-8 animate-spin text-ink" />
          <span>
            {isDrive
              ? "Saving encrypted Drive session and loading your files..."
              : "Validating OAuth state and loading your workspace..."}
          </span>
        </div>
      )}
    </AuthShell>
  );
}

export default function GoogleCallbackPage() {
  return (
    <Suspense fallback={null}>
      <GoogleCallbackInner />
    </Suspense>
  );
}
