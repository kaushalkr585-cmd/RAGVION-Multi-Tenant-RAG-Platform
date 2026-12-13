"use client";

import React from "react";
import Link from "next/link";
import { RagvionLogo } from "./shared/RagvionLogo";
import { useTheme } from "./ThemeProvider";

interface AuthShellProps {
  title: string;
  subtitle?: string;
  children: React.ReactNode;
  footer?: React.ReactNode;
}

export function AuthShell({ title, subtitle, children, footer }: AuthShellProps) {
  const { theme, isInitialized } = useTheme();

  return (
    <main className="min-h-screen flex flex-col justify-center items-center px-5 py-12">
      <div className="w-full max-w-[440px] space-y-6">
        <div className="flex flex-col items-center text-center space-y-3">
          <Link href="/" className="inline-flex items-center gap-2.5 group">
            <RagvionLogo showWordmark={false} size="lg" />
            <span className="font-serif text-3xl tracking-[-0.015em] font-medium text-ink">
              Ragvion
            </span>
          </Link>
          <div>
            <h1 className="font-serif text-3xl font-light tracking-[-0.015em] text-ink m-0">{title}</h1>
            {subtitle && <p className="text-sm text-muted mt-1.5 m-0">{subtitle}</p>}
          </div>
        </div>

        <section className="paper-card rounded-3xl p-6 sm:p-8 shadow-sm">{children}</section>

        {footer && <div className="text-center text-xs text-muted">{footer}</div>}
        <span className="sr-only">{isInitialized ? theme : ""}</span>
      </div>
    </main>
  );
}
