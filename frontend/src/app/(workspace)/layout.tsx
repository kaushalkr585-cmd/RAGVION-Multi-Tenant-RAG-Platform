import { randomUUID } from "node:crypto";
import type { ReactNode } from "react";
import RagvionHomeClient from "../RagvionHomeClient";

export const dynamic = "force-dynamic";

export default function WorkspaceLayout({ children }: { children: ReactNode }) {
  const initialGreetingSessionKey = `initial-${randomUUID()}`;

  return (
    <>
      <RagvionHomeClient
        initialGreeting={null}
        initialGreetingSessionKey={initialGreetingSessionKey}
      />
      {children}
    </>
  );
}
