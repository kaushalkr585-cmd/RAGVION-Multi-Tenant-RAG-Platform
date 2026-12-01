"use client";

import React, { Suspense, useEffect } from "react";
import { useRouter, useSearchParams } from "next/navigation";

function RegisterRedirectInner() {
  const router = useRouter();
  const params = useSearchParams();
  useEffect(() => {
    const next = params.get("next");
    const target = next ? `/auth?mode=register&next=${encodeURIComponent(next)}` : "/auth?mode=register";
    router.replace(target);
  }, [params, router]);
  return <div className="p-10 text-center text-sm text-muted">Redirecting to create account...</div>;
}

export default function RegisterRedirectPage() {
  return (
    <Suspense fallback={<div className="p-10 text-center text-sm text-muted">Loading...</div>}>
      <RegisterRedirectInner />
    </Suspense>
  );
}
