"use client";

import React, { useEffect, useState } from "react";
import { API_BASE } from "@/lib/api";

interface UserAvatarProps {
  name: string;
  avatarUrl?: string | null;
  size?: "sm" | "md" | "lg";
  className?: string;
}

const SIZE_CLASSES: Record<NonNullable<UserAvatarProps["size"]>, string> = {
  sm: "w-8 h-8 text-xs",
  md: "w-11 h-11 text-base",
  lg: "w-14 h-14 text-lg",
};

function resolveAvatarSrc(rawUrl?: string | null): string | null {
  if (!rawUrl) return null;
  const trimmed = rawUrl.trim();
  if (!trimmed) return null;
  if (/^(https?:)?\/\//i.test(trimmed) || trimmed.startsWith("data:") || trimmed.startsWith("blob:")) {
    return trimmed;
  }
  const backendOrigin = API_BASE.replace(/\/api\/v1\/?$/, "");
  if (trimmed.startsWith("/")) {
    return `${backendOrigin}${trimmed}`;
  }
  return `${backendOrigin}/${trimmed}`;
}

export function UserAvatar({ name, avatarUrl, size = "md", className = "" }: UserAvatarProps) {
  const [imgError, setImgError] = useState(false);

  useEffect(() => {
    setImgError(false);
  }, [avatarUrl]);

  const resolvedSrc = resolveAvatarSrc(avatarUrl);
  const initialLetter = (name?.trim().slice(0, 1) || "R").toUpperCase();
  const dims = SIZE_CLASSES[size];

  if (resolvedSrc && !imgError) {
    return (
      <span
        className={`${dims} rounded-full overflow-hidden shrink-0 border border-[var(--border-subtle)] bg-obsidian inline-flex items-center justify-center select-none ${className}`}
      >
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={resolvedSrc}
          alt={name || "User profile picture"}
          referrerPolicy="no-referrer"
          onError={() => setImgError(true)}
          className="w-full h-full object-cover"
        />
      </span>
    );
  }

  return (
    <span
      className={`${dims} rounded-full bg-obsidian text-alabaster font-semibold flex items-center justify-center uppercase shrink-0 select-none ${className}`}
    >
      {initialLetter}
    </span>
  );
}
