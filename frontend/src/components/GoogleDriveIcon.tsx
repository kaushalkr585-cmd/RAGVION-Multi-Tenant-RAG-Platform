import React from "react";
import Image from "next/image";

export function GoogleDriveIcon({ className = "w-4 h-4" }: { className?: string }) {
  return (
    <Image
      src="/google-drive-logo-2026.png"
      alt=""
      aria-hidden="true"
      width={256}
      height={256}
      className={`inline-block object-contain ${className}`}
    />
  );
}
