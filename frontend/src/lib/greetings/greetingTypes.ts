export type GreetingPeriod = "morning" | "afternoon" | "evening" | "late";

export type GreetingCategory =
  | "morning"
  | "afternoon"
  | "evening"
  | "late_night"
  | "professional"
  | "conversational"
  | "minimalist"
  | "creative"
  | "ai_themed"
  | "productivity"
  | "research"
  | "document"
  | "knowledge_discovery"
  | "motivational"
  | "saas_premium";

export type GreetingContextTag =
  | "general"
  | "new_conversation"
  | "document_uploaded"
  | "research_activity"
  | "returning_conversation";

export interface GreetingEntry {
  id: string;
  text: string;
  category: GreetingCategory;
  timePeriods: readonly GreetingPeriod[];
  contextTags: readonly GreetingContextTag[];
  similarityGroup: string;
  weight: number;
}

export interface LocalTimeParts {
  timeZone: string;
  hour: number;
  minute: number;
  second: number;
  dateKey: string;
}

export interface DynamicGreeting {
  id?: string;
  headline: string;
  subtext: string;
  category?: GreetingCategory;
  period?: GreetingPeriod;
  similarityGroup?: string;
  contextMode?: GreetingContextTag;
}

export interface GreetingResolvedContext {
  period: GreetingPeriod;
  timeZone: string;
  primaryContext: GreetingContextTag;
  hasUploadedDocuments: boolean;
  documentCount: number;
  hasResearchActivity: boolean;
  isNewConversation: boolean;
  isReturningConversation: boolean;
  allowGreeting: boolean;
}

export interface GreetingHistoryState {
  recentIds: string[];
  recentSimilarityGroups: string[];
  recentCategories: GreetingCategory[];
  recentStems: string[];
  lastId: string | null;
  lastSimilarityGroup: string | null;
  lastCategory: GreetingCategory | null;
  lastDisplayedAt: number;
}

export type GreetingInitializationReason =
  | "new_workspace"
  | "new_chat"
  | "time_boundary"
  | "session_switch";

export interface GreetingLifecycleSnapshot {
  greetingInitialized: boolean;
  greetingAnimationCompleted: boolean;
  activeGreeting: DynamicGreeting | null;
  activeGreetingSessionKey: string | null;
  animationRunId: number;
}
