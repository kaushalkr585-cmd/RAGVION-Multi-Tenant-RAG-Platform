import { randomInt, randomUUID } from "node:crypto";
import { cookies } from "next/headers";
import type { ReactNode } from "react";
import { ALL_GREETING_PERIODS } from "@/lib/greetings/greetingCategories";
import { GREETING_LIBRARY, GREETING_SUBTITLE, LAST_GREETING_COOKIE } from "@/lib/greetings/greetingLibrary";
import RagvionHomeClient from "../RagvionHomeClient";

export const dynamic = "force-dynamic";

// The first response has no reliable browser clock or document context.
const openingGreetings = GREETING_LIBRARY.filter((entry) =>
  ALL_GREETING_PERIODS.every((period) => entry.timePeriods.includes(period)) &&
  (entry.contextTags.includes("general") || entry.contextTags.includes("new_conversation"))
);

export default async function WorkspaceLayout({ children }: { children: ReactNode }) {
  const initialGreetingSessionKey = `initial-${randomUUID()}`;
  const lastId = (await cookies()).get(LAST_GREETING_COOKIE)?.value;
  const candidates = openingGreetings.filter((entry) => entry.id !== lastId);
  const entry = candidates[randomInt(candidates.length)];
  const initialGreeting = {
    id: entry.id,
    headline: entry.text,
    subtext: GREETING_SUBTITLE,
    category: entry.category,
    similarityGroup: entry.similarityGroup,
  };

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
