import type {
  GreetingCategory,
  GreetingContextTag,
  GreetingPeriod,
} from "./greetingTypes";

export const ALL_GREETING_PERIODS: readonly GreetingPeriod[] = [
  "morning",
  "afternoon",
  "evening",
  "late",
] as const;

export interface GreetingCategoryDescriptor {
  id: GreetingCategory;
  label: string;
  baseWeight: number;
  preferredPeriods: readonly GreetingPeriod[];
  preferredContexts: readonly GreetingContextTag[];
}

export const PERIOD_TO_PRIMARY_CATEGORY: Record<GreetingPeriod, GreetingCategory> = {
  morning: "morning",
  afternoon: "afternoon",
  evening: "evening",
  late: "late_night",
};

export const GREETING_CATEGORIES: Record<GreetingCategory, GreetingCategoryDescriptor> = {
  morning: {
    id: "morning",
    label: "Morning",
    baseWeight: 1.5,
    preferredPeriods: ["morning"],
    preferredContexts: ["new_conversation", "general"],
  },
  afternoon: {
    id: "afternoon",
    label: "Afternoon",
    baseWeight: 1.5,
    preferredPeriods: ["afternoon"],
    preferredContexts: ["new_conversation", "general"],
  },
  evening: {
    id: "evening",
    label: "Evening",
    baseWeight: 1.5,
    preferredPeriods: ["evening"],
    preferredContexts: ["new_conversation", "general"],
  },
  late_night: {
    id: "late_night",
    label: "Late Night",
    baseWeight: 1.5,
    preferredPeriods: ["late"],
    preferredContexts: ["new_conversation", "general"],
  },
  professional: {
    id: "professional",
    label: "Professional",
    baseWeight: 1.0,
    preferredPeriods: ALL_GREETING_PERIODS,
    preferredContexts: ["general", "new_conversation"],
  },
  conversational: {
    id: "conversational",
    label: "Friendly Conversational",
    baseWeight: 1.15,
    preferredPeriods: ALL_GREETING_PERIODS,
    preferredContexts: ["new_conversation", "general"],
  },
  minimalist: {
    id: "minimalist",
    label: "Minimalist",
    baseWeight: 1.1,
    preferredPeriods: ALL_GREETING_PERIODS,
    preferredContexts: ["new_conversation", "general"],
  },
  creative: {
    id: "creative",
    label: "Creative",
    baseWeight: 1.0,
    preferredPeriods: ALL_GREETING_PERIODS,
    preferredContexts: ["new_conversation", "general"],
  },
  ai_themed: {
    id: "ai_themed",
    label: "AI-Themed",
    baseWeight: 1.1,
    preferredPeriods: ALL_GREETING_PERIODS,
    preferredContexts: ["general", "new_conversation"],
  },
  productivity: {
    id: "productivity",
    label: "Productivity-Focused",
    baseWeight: 1.05,
    preferredPeriods: ALL_GREETING_PERIODS,
    preferredContexts: ["new_conversation", "general"],
  },
  research: {
    id: "research",
    label: "Research-Focused",
    baseWeight: 1.15,
    preferredPeriods: ALL_GREETING_PERIODS,
    preferredContexts: ["research_activity", "document_uploaded"],
  },
  document: {
    id: "document",
    label: "Document-Focused",
    baseWeight: 1.2,
    preferredPeriods: ALL_GREETING_PERIODS,
    preferredContexts: ["document_uploaded", "research_activity"],
  },
  knowledge_discovery: {
    id: "knowledge_discovery",
    label: "Knowledge Discovery",
    baseWeight: 1.1,
    preferredPeriods: ALL_GREETING_PERIODS,
    preferredContexts: ["research_activity", "document_uploaded", "new_conversation"],
  },
  motivational: {
    id: "motivational",
    label: "Motivational",
    baseWeight: 0.95,
    preferredPeriods: ALL_GREETING_PERIODS,
    preferredContexts: ["new_conversation", "general"],
  },
  saas_premium: {
    id: "saas_premium",
    label: "Premium SaaS",
    baseWeight: 1.15,
    preferredPeriods: ALL_GREETING_PERIODS,
    preferredContexts: ["new_conversation", "general"],
  },
};

export const ALL_CATEGORY_KEYS: readonly GreetingCategory[] = Object.keys(
  GREETING_CATEGORIES
) as GreetingCategory[];
