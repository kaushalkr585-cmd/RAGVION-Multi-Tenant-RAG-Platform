import { randomUUID } from "node:crypto";
import { notFound } from "next/navigation";
import { selectDynamicGreeting } from "@/lib/greetings";
import RagvionHomeClient from "../RagvionHomeClient";

export const dynamic = "force-dynamic";

interface RagvionRouteProps {
  params: Promise<{ path?: string[] }>;
}

export default async function RagvionRoute({ params }: RagvionRouteProps) {
  const { path = [] } = await params;
  let initialConversationId: string | null = null;

  if (path.length > 0) {
    if (path.length !== 2 || path[0] !== "c" || !path[1]) notFound();
    initialConversationId = path[1];
  }

  const initialGreetingSessionKey = `initial-${randomUUID()}`;
  const initialGreeting = selectDynamicGreeting({
    isGuest: true,
    sessionKey: initialGreetingSessionKey,
  });

  return (
    <RagvionHomeClient
      initialGreeting={initialGreeting}
      initialGreetingSessionKey={initialGreetingSessionKey}
      initialConversationId={initialConversationId}
    />
  );
}
