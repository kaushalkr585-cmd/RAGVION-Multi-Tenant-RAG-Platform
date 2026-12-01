"use client";

import { useEffect } from "react";
import { useRouter } from "next/navigation";

export default function TracesRedirectPage() {
  const router = useRouter();

  useEffect(() => {
    router.replace("/?tab=eval");
  }, [router]);

  return null;
}
