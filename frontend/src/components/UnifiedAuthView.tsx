"use client";

import React, { useMemo, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Loader2, LogIn, UserPlus, AlertCircle, CheckCircle2, Eye, EyeOff } from "@/components/icons";
import { AuthShell } from "@/components/AuthShell";
import { authGetGoogleUrl, authLogin, authRegister } from "@/lib/api";

interface UnifiedAuthViewProps {
  initialMode?: "login" | "register";
}

export function UnifiedAuthView({ initialMode }: UnifiedAuthViewProps) {
  const router = useRouter();
  const params = useSearchParams();
  const rawMode = params.get("mode");
  const resolvedInitial: "login" | "register" =
    rawMode === "register" || initialMode === "register" ? "register" : "login";

  const rawNext = params.get("next") || "/";
  const nextUrl = rawNext.startsWith("/") ? rawNext : "/";

  const [mode, setMode] = useState<"login" | "register">(resolvedInitial);
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirmPassword, setShowConfirmPassword] = useState(false);
  const [loading, setLoading] = useState(false);
  const [googleLoading, setGoogleLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [verificationToken, setVerificationToken] = useState<string | null>(null);

  const switchMode = (nextMode: "login" | "register") => {
    setMode(nextMode);
    setError(null);
    if (typeof window !== "undefined") {
      const qs = new URLSearchParams(window.location.search);
      qs.set("mode", nextMode);
      window.history.replaceState(null, "", `/auth?${qs.toString()}`);
    }
  };

  const strength = useMemo(() => {
    let score = 0;
    const checks = {
      length: password.length >= 8,
      letter: /[a-zA-Z]/.test(password),
      digit: /\d/.test(password),
      extra: /[^a-zA-Z0-9]/.test(password) && /[A-Z]/.test(password),
    };
    if (checks.length) score++;
    if (checks.letter) score++;
    if (checks.digit) score++;
    if (checks.extra) score++;
    const label =
      score === 0 ? "Empty" : score <= 2 ? "Weak" : score === 3 ? "Good" : "Strong";
    const color =
      score <= 1
        ? "bg-red-500"
        : score === 2
        ? "bg-amber-500"
        : score === 3
        ? "bg-blue-500"
        : "bg-emerald-600";
    return { score, label, color, checks };
  }, [password]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);

    if (mode === "register") {
      if (!strength.checks.length || !strength.checks.letter || !strength.checks.digit) {
        setError("Password must be at least 8 characters and include both letters and numbers.");
        return;
      }
      if (password !== confirmPassword) {
        setError("Passwords do not match.");
        return;
      }
      setLoading(true);
      try {
        const res = await authRegister({ name, email, password });
        if (res.verification_token_preview) {
          setVerificationToken(res.verification_token_preview);
        } else {
          router.replace(nextUrl);
        }
      } catch (err: any) {
        setError(err.message || "Registration failed.");
      } finally {
        setLoading(false);
      }
      return;
    }

    setLoading(true);
    try {
      await authLogin({ email, password });
      router.replace(nextUrl);
    } catch (err: any) {
      setError(err.message || "Unable to sign in. Check your credentials.");
    } finally {
      setLoading(false);
    }
  };

  const handleGoogleAuth = async () => {
    setError(null);
    setGoogleLoading(true);
    try {
      const { authorization_url } = await authGetGoogleUrl(nextUrl);
      window.location.href = authorization_url;
    } catch (err: any) {
      setError(err.message || "Google OAuth unavailable.");
      setGoogleLoading(false);
    }
  };

  if (verificationToken) {
    return (
      <AuthShell
        title="Verify your email"
        subtitle="Your account & default workspace are ready."
      >
        <div className="space-y-4 text-center">
          <CheckCircle2 className="w-10 h-10 text-emerald-600 mx-auto" />
          <p className="text-sm text-ink m-0">
            Account created for <strong>{email}</strong>. Verify your email or enter Ragvion now.
          </p>
          <div className="flex flex-col gap-2.5 pt-2">
            <Link
              href={`/auth/verify-email?token=${encodeURIComponent(verificationToken)}`}
              className="w-full h-11 rounded-xl bg-obsidian text-alabaster text-sm font-semibold flex items-center justify-center"
            >
              Verify Email Address
            </Link>
            <button
              type="button"
              onClick={() => router.replace(nextUrl)}
              className="w-full h-10 rounded-xl border border-black/15 dark:border-white/15 text-xs font-medium text-ink cursor-pointer"
            >
              Continue to Ragvion
            </button>
          </div>
        </div>
      </AuthShell>
    );
  }

  return (
    <AuthShell
      title={mode === "login" ? "Welcome back" : "Create your workspace"}
      subtitle={
        mode === "login"
          ? "Sign in to unlock persistent conversations, Drive sync, and RAGAS telemetry."
          : "Save documents, persistent chat threads, Google Drive sync, and evaluation runs."
      }
      footer={
        <div className="space-y-2">
          <div>
            {mode === "login" ? (
              <>
                New to Ragvion?{" "}
                <button
                  type="button"
                  onClick={() => switchMode("register")}
                  className="font-semibold text-ink underline underline-offset-4 cursor-pointer"
                >
                  Create an account
                </button>
              </>
            ) : (
              <>
                Already have an account?{" "}
                <button
                  type="button"
                  onClick={() => switchMode("login")}
                  className="font-semibold text-ink underline underline-offset-4 cursor-pointer"
                >
                  Sign in
                </button>
              </>
            )}
          </div>
          <div>
            <Link href="/" className="text-muted hover:text-ink underline underline-offset-4">
              Continue as Guest without signing in
            </Link>
          </div>
        </div>
      }
    >
      <div className="space-y-5">
        {/* Mode Switcher Tabs */}
        <div className="grid grid-cols-2 p-1 rounded-xl bg-stone/80 border border-black/8 dark:border-white/10">
          <button
            type="button"
            onClick={() => switchMode("login")}
            className={`h-9 rounded-lg text-xs font-semibold transition cursor-pointer ${
              mode === "login"
                ? "bg-paper text-ink shadow-xs"
                : "text-muted hover:text-ink"
            }`}
          >
            Sign In
          </button>
          <button
            type="button"
            onClick={() => switchMode("register")}
            className={`h-9 rounded-lg text-xs font-semibold transition cursor-pointer ${
              mode === "register"
                ? "bg-paper text-ink shadow-xs"
                : "text-muted hover:text-ink"
            }`}
          >
            Create Account
          </button>
        </div>

        {error && (
          <div className="p-3.5 rounded-2xl bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-900/50 text-xs text-red-700 dark:text-red-300 flex items-start gap-2">
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}

        <button
          type="button"
          onClick={handleGoogleAuth}
          disabled={googleLoading || loading}
          className="w-full h-11 rounded-xl border border-black/15 dark:border-white/15 bg-paper hover:bg-alabaster text-sm font-medium text-ink flex items-center justify-center gap-2.5 transition cursor-pointer disabled:opacity-50"
        >
          {googleLoading ? (
            <Loader2 className="w-4 h-4 animate-spin" />
          ) : (
            <svg className="w-4 h-4" viewBox="0 0 24 24" aria-hidden="true">
              <path
                fill="#4285F4"
                d="M23.745 12.27c0-.7-.06-1.4-.19-2.07H12v4.51h6.6c-.29 1.52-1.14 2.82-2.4 3.68v3.05h3.88c2.27-2.09 3.665-5.17 3.665-9.17Z"
              />
              <path
                fill="#34A853"
                d="M12 24c3.24 0 5.95-1.08 7.93-2.91l-3.88-3.05c-1.08.72-2.45 1.16-4.05 1.16-3.12 0-5.77-2.11-6.72-4.96H1.29v3.14C3.26 21.3 7.31 24 12 24Z"
              />
              <path
                fill="#FBBC05"
                d="M5.28 14.24c-.24-.72-.38-1.49-.38-2.24s.14-1.52.38-2.24V6.62H1.29C.47 8.24 0 10.06 0 12s.47 3.76 1.29 5.38l3.99-3.14Z"
              />
              <path
                fill="#EA4335"
                d="M12 4.75c1.77 0 3.35.61 4.6 1.8l3.42-3.42C17.95 1.19 15.24 0 12 0 7.31 0 3.26 2.7 1.29 6.62l3.99 3.14c.95-2.85 3.6-4.96 6.72-4.96Z"
              />
            </svg>
          )}
          Continue with Google
        </button>

        <div className="relative flex py-1 items-center">
          <div className="flex-grow border-t border-black/10 dark:border-white/10" />
          <span className="shrink mx-3 text-[11px] uppercase tracking-wider text-muted">or</span>
          <div className="flex-grow border-t border-black/10 dark:border-white/10" />
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          {mode === "register" && (
            <div>
              <label className="block text-xs font-medium text-muted mb-1.5">Full Name</label>
              <input
                type="text"
                required
                minLength={2}
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Jane Doe"
                className="w-full h-11 px-3.5 rounded-xl bg-alabaster border border-black/10 dark:border-white/10 text-sm text-ink outline-none focus:border-obsidian"
              />
            </div>
          )}

          <div>
            <label className="block text-xs font-medium text-muted mb-1.5">Email Address</label>
            <input
              type="email"
              required
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="name@company.com"
              className="w-full h-11 px-3.5 rounded-xl bg-alabaster border border-black/10 dark:border-white/10 text-sm text-ink outline-none focus:border-obsidian"
            />
          </div>

          <div>
            <div className="flex items-center justify-between mb-1.5">
              <label className="block text-xs font-medium text-muted">Password</label>
              {mode === "login" && (
                <Link href="/auth/forgot-password" className="text-xs text-ink underline underline-offset-2">
                  Forgot password?
                </Link>
              )}
            </div>
            <div className="relative">
              <input
                type={showPassword ? "text" : "password"}
                required
                minLength={mode === "register" ? 8 : 1}
                autoComplete={mode === "register" ? "new-password" : "current-password"}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="••••••••"
                className="w-full h-11 pl-3.5 pr-10 rounded-xl bg-alabaster border border-black/10 dark:border-white/10 text-sm text-ink outline-none focus:border-obsidian"
              />
              <button
                type="button"
                onClick={() => setShowPassword((p) => !p)}
                aria-label={showPassword ? "Hide password" : "Show password"}
                className="absolute right-3 top-1/2 -translate-y-1/2 text-muted hover:text-ink cursor-pointer"
              >
                {showPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
              </button>
            </div>

            {mode === "register" && password.length > 0 && (
              <div className="mt-2 space-y-1.5">
                <div className="flex items-center gap-1.5">
                  {[1, 2, 3, 4].map((step) => (
                    <div
                      key={step}
                      className={`h-1.5 flex-1 rounded-full transition-colors ${
                        strength.score >= step ? strength.color : "bg-stone"
                      }`}
                    />
                  ))}
                  <span className="text-[11px] font-mono text-muted ml-1">{strength.label}</span>
                </div>
                <div className="text-[11px] text-muted">
                  Minimum 8 characters, with at least one letter and one number.
                </div>
              </div>
            )}
          </div>

          {mode === "register" && (
            <div>
              <label className="block text-xs font-medium text-muted mb-1.5">Confirm Password</label>
              <div className="relative">
                <input
                  type={showConfirmPassword ? "text" : "password"}
                  required
                  minLength={8}
                  autoComplete="new-password"
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  placeholder="••••••••"
                  className="w-full h-11 pl-3.5 pr-10 rounded-xl bg-alabaster border border-black/10 dark:border-white/10 text-sm text-ink outline-none focus:border-obsidian"
                />
                <button
                  type="button"
                  onClick={() => setShowConfirmPassword((p) => !p)}
                  aria-label={showConfirmPassword ? "Hide confirm password" : "Show confirm password"}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-muted hover:text-ink cursor-pointer"
                >
                  {showConfirmPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                </button>
              </div>
            </div>
          )}

          <button
            type="submit"
            disabled={loading || googleLoading}
            className="w-full h-11 rounded-xl bg-obsidian hover:opacity-90 text-alabaster text-sm font-semibold flex items-center justify-center gap-2 transition cursor-pointer disabled:opacity-50"
          >
            {loading ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : mode === "login" ? (
              <LogIn className="w-4 h-4" />
            ) : (
              <UserPlus className="w-4 h-4" />
            )}
            {mode === "login" ? "Sign In" : "Create Account"}
          </button>
        </form>
      </div>
    </AuthShell>
  );
}
