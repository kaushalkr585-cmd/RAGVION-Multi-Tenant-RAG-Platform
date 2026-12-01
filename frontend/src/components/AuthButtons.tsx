"use client";

import React from "react";
import Link from "next/link";
import { LogIn } from "@/components/icons";

interface AuthButtonsProps {
  nextParam: string;
}

/**
 * Single unified authentication button (links to /auth which supports both Sign In and Sign Up).
 */
export function AuthButtons({ nextParam }: AuthButtonsProps) {
  return (
    <div className="flex items-center" data-testid="auth-buttons">
      <Link
        href={`/auth?mode=login&next=${nextParam}`}
        className="h-8 sm:h-9 px-3 sm:px-4 rounded-full bg-obsidian hover:opacity-90 text-alabaster text-[11.5px] sm:text-xs font-medium inline-flex items-center gap-1.5 transition whitespace-nowrap"
      >
        <LogIn className="w-3.5 h-3.5" />
        <span>Sign In</span>
      </Link>
    </div>
  );
}
