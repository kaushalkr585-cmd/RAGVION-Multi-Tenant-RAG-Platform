"use client";

import React from "react";
import Link from "next/link";
import { Lock, LogIn } from "@/components/icons";

interface GuestSignInGateProps {
  title: string;
  description: string;
}

export function GuestSignInGate({ title, description }: GuestSignInGateProps) {
  return (
    <div className="max-w-xl w-full mx-auto px-5 py-16">
      <div className="paper-card rounded-2xl p-8 sm:p-10 text-center space-y-5">
        <div className="w-11 h-11 rounded-xl bg-stone text-ink flex items-center justify-center mx-auto border border-[var(--border-subtle)]">
          <Lock className="w-5 h-5" />
        </div>
        <div className="space-y-2">
          <h2 className="font-sans text-xl font-semibold tracking-[-0.015em] text-ink m-0">{title}</h2>
          <p className="text-sm text-secondary max-w-md mx-auto leading-relaxed m-0">{description}</p>
        </div>
        <div className="pt-1 flex flex-col items-center gap-2.5">
          <Link
            href="/auth?mode=login&next=%2F%3Ftab%3Dsettings"
            className="h-9 px-4 rounded-lg bg-obsidian text-alabaster text-xs font-medium inline-flex items-center gap-2 hover:opacity-90 transition"
          >
            <LogIn className="w-3.5 h-3.5" />
            <span>Sign in / Create account</span>
          </Link>
          <p className="text-[11.5px] text-muted m-0">
            Or switch themes anytime from the bottom-left profile menu.
          </p>
        </div>
      </div>
    </div>
  );
}
