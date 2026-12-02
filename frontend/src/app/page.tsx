import { randomUUID } from "node:crypto";
import { selectDynamicGreeting } from "@/lib/greetings";
import RagvionHomeClient from "./RagvionHomeClient";

export const dynamic = "force-dynamic";

export default function RagvionHomePage() {
  const initialGreetingSessionKey = `initial-${randomUUID()}`;
  const initialGreeting = selectDynamicGreeting({
    isGuest: true,
    sessionKey: initialGreetingSessionKey,
  });

  return (
    <RagvionHomeClient
      initialGreeting={initialGreeting}
      initialGreetingSessionKey={initialGreetingSessionKey}
    />
  );
}
