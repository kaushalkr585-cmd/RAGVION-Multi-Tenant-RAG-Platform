"use client";

import React, { Suspense } from "react";
import { UnifiedAuthView } from "@/components/UnifiedAuthView";

export default function AuthPage() {
  return (
    <Suspense fallback={<div className="p-10 text-center text-sm text-muted">Loading authentication...</div>}>
      <UnifiedAuthView />
    </Suspense>
  );
}
