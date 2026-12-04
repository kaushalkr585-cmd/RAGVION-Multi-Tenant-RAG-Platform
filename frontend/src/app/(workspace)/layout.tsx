import { randomUUID } from "node:crypto";
import type { ReactNode } from "react";
import { selectDynamicGreeting } from "@/lib/greetings";
import RagvionHomeClient from "../RagvionHomeClient";

export const dynamic = "force-dynamic";

export default function WorkspaceLayout({ children }: { children: ReactNode }) {
  const initialGreetingSessionKey = `initial-${randomUUID()}`;
  const initialGreeting = selectDynamicGreeting({
    isGuest: true,
    sessionKey: initialGreetingSessionKey,
  });

  return (
    <>
      <RagvionHomeClient
        initialGreeting={initialGreeting}
        initialGreetingSessionKey={initialGreetingSessionKey}
      />
      {children}
    </>
  );
}
