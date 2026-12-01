"use client";

import React, { Suspense, useEffect } from "react";
import { useRouter, useSearchParams } from "next/navigation";

function LoginRedirectInner() {
  const router = useRouter();
  const params = useSearchParams();
  useEffect(() => {
    const next = params.get("next");
    const target = next ? `/auth?mode=login&next=${encodeURIComponent(next)}` : "/auth?mode=login";
    router.replace(target);
  }, [params, router]);
  return <div className="p-10 text-center text-sm text-muted">Redirecting to sign in...</div>;
}

export default function LoginRedirectPage() {
  return (
    <Suspense fallback={<div className="p-10 text-center text-sm text-muted">Loading...</div>}>
      <LoginRedirectInner />
    </Suspense>
  );
}
