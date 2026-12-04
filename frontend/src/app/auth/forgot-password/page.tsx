"use client";

import React, { useState } from "react";
import Link from "next/link";
import { Loader2, Mail, AlertCircle, CheckCircle2 } from "@/components/icons";
import { AuthShell } from "@/components/AuthShell";
import { authForgotPassword } from "@/lib/api";

export default function ForgotPasswordPage() {
  const [email, setEmail] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [resetToken, setResetToken] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const res = await authForgotPassword(email);
      setMessage(res.message);
      if (res.token_preview) setResetToken(res.token_preview);
    } catch (err: any) {
      setError(err.message || "Request failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <AuthShell
      title="Reset your password"
      subtitle="Enter your email address and I'll email you a single-use password reset link."
      footer={
        <Link href="/auth?mode=login" className="font-semibold text-ink underline underline-offset-4">
          Back to sign in
        </Link>
      }
    >
      <div className="space-y-4">
        {error && (
          <div className="p-3.5 rounded-2xl bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-900/50 text-xs text-red-700 dark:text-red-300 flex items-start gap-2">
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}

        {message ? (
          <div className="space-y-4">
            <div className="p-4 rounded-2xl bg-emerald-50 dark:bg-emerald-950/30 border border-emerald-200 dark:border-emerald-900/50 text-xs text-emerald-800 dark:text-emerald-300 flex items-start gap-2.5">
              <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{message}</span>
            </div>
            {resetToken && (
              <Link
                href={`/auth/reset-password?token=${encodeURIComponent(resetToken)}`}
                className="w-full h-11 rounded-xl bg-obsidian text-alabaster text-sm font-semibold flex items-center justify-center"
              >
                Continue to Reset Password
              </Link>
            )}
          </div>
        ) : (
          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label className="block text-xs font-medium text-muted mb-1.5">Email Address</label>
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="name@company.com"
                className="w-full h-11 px-3.5 rounded-xl bg-alabaster border border-black/10 dark:border-white/10 text-sm text-ink outline-none focus:border-obsidian"
              />
            </div>

            <button
              type="submit"
              disabled={loading}
              className="w-full h-11 rounded-xl bg-obsidian hover:opacity-90 text-alabaster text-sm font-semibold flex items-center justify-center gap-2 transition cursor-pointer disabled:opacity-50"
            >
              {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Mail className="w-4 h-4" />}
              Send Reset Instructions
            </button>
          </form>
        )}
      </div>
    </AuthShell>
  );
}
