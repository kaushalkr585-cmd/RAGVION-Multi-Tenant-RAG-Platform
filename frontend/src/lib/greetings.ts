/** Curated, local greeting library. Selection is deterministic per empty-chat visit. */
export interface DynamicGreeting {
  headline: string;
  subtext: string;
}

type GreetingCategory = "returning" | "new" | "documents" | "research" | "technical" | "minimal" | "thoughtful" | "time";

const GREETINGS: Record<GreetingCategory, string[]> = {
  returning: [
    "Good to see you again, {{name}}.", "Welcome back, {{name}}. Your workspace is ready.", "Nice to have you back. What shall we explore?",
    "Ready to pick up where you left off?", "Welcome back. Where would you like to begin?", "Good to have you here again, {{name}}.",
    "Your workspace is ready when you are.", "Back for another question?", "What would you like to continue exploring?",
    "A fresh session, with your workspace close at hand.", "Ready for the next thread, {{name}}?", "What should we make sense of today?",
    "Welcome back. What has your attention today?", "Pick up an earlier idea or start somewhere new.", "Glad to have you back in your workspace.",
    "Your documents and ideas are ready to revisit.", "Where did your curiosity take you next?", "Good to see you. What are we working through?",
    "Back again. What would be useful to figure out?", "Shall we continue with a question?", "Your next line of inquiry can start here.",
    "Welcome back. What would you like to understand?", "Ready when you are, {{name}}.", "Let's return to the work that matters to you.",
    "What would you like to explore in this session?", "A good place to pick up a thought.", "Your workspace is waiting, {{name}}.",
    "What would you like to look into now?", "Let's make a little progress on something.", "Welcome back. What can I help clarify?",
  ],
  new: [
    "What would you like to work on today?", "Where should we begin?", "What can I help you figure out?",
    "Let's explore something interesting.", "What question brought you here?", "What would be useful to understand?",
    "Start with a question, a document, or an idea.", "What would you like to make sense of?", "Where would you like to start exploring?",
    "What are you hoping to learn?", "Tell me what you're working on.", "What would you like to investigate?",
    "Bring a question and we can work through it.", "What should we tackle first?", "What would you like a hand with?",
    "A new session starts with your question.", "What are you curious about today?", "What would you like to get clear on?",
    "Is there something you'd like to explore?", "Let's start wherever you are.", "What would you like to think through?",
    "What can we look into together?", "What's the first thing on your mind?", "What would make this session useful?",
    "What are you trying to answer?", "Let's begin with what matters to you.", "What would you like to work out?",
    "What's worth exploring today?", "Where can I help you get started?", "What would you like to ask?",
  ],
  documents: [
    "Your documents are ready. What would you like to discover?", "What should we uncover in your documents?", "Ready to explore your knowledge base?",
    "Have a question about the files you've uploaded?", "Which document should we start with?", "What would you like to find in your files?",
    "Let's follow the evidence in your documents.", "What do your sources say about it?", "Ask a question and I'll look through your documents.",
    "What should we read closely today?", "Your files are here when you need them.", "Would a summary of your documents help?",
    "Let's trace an answer back to its source.", "What are you hoping to learn from your files?", "Have a question for your documents?",
    "Where in your knowledge base should we look?", "What do you want to compare across these files?", "Let's find the passages that matter.",
    "What would you like to extract from your documents?", "Your sources are ready for a closer look.", "Which claim should we check against the files?",
    "Want to connect a few ideas across your documents?", "Let's see what your uploaded material can tell us.", "What should we look up in your workspace?",
    "Ask about a file and explore the supporting passages.", "Would you like to find a detail in your documents?", "Let's make the useful parts easier to find.",
    "What patterns might your files reveal?", "Where should we look for supporting evidence?", "What can we learn from the material you've gathered?",
  ],
  research: [
    "What are we investigating today?", "Let's look into something interesting.", "What would you like to understand better?",
    "Have a question worth exploring?", "What evidence are you looking for?", "Which idea deserves a closer look?",
    "Let's follow the question wherever it leads.", "What are you trying to find out?", "What topic has your attention?",
    "Let's examine the details together.", "What would you like to learn more about?", "Where should our inquiry begin?",
    "What are we trying to make sense of?", "Let's take a closer look at the question.", "What would you like to investigate first?",
    "Which part of the problem feels least clear?", "What finding are you looking for?", "Let's work from the evidence outward.",
    "What would you like to compare or verify?", "What question is guiding your research?", "Let's explore the reasoning behind it.",
    "What do you want to know before you decide?", "What deserves a careful read?", "Let's make room for a better question.",
    "What would you like to test against the evidence?", "What is the point you want to get to?", "Let's unpack the subject step by step.",
    "Which detail would help move your research forward?", "What question should we chase down?", "What would you like to get to the bottom of?",
  ],
  technical: [
    "What are we building today?", "Working through a technical challenge?", "What problem are we solving?",
    "Ready to explore an idea?", "What part of the system needs a closer look?", "Which technical question can I help untangle?",
    "Let's reason through the implementation.", "What are you trying to make work?", "Where is the code or design getting stuck?",
    "What would you like to debug or understand?", "Let's break the problem into smaller pieces.", "What should the system do next?",
    "What trade-off are you weighing?", "Have a design question to work through?", "What is the simplest path to a reliable fix?",
    "Which part of the stack are you exploring?", "Let's work through the technical details.", "What behavior are you trying to verify?",
    "What would you like to prototype in thought first?", "Which constraint matters most here?", "Let's trace the issue to its source.",
    "What does the implementation need to preserve?", "What would a useful technical answer look like?", "What are you trying to optimize?",
    "Where should we start in the codebase?", "Let's map the moving parts before changing anything.", "What would you like to build or improve?",
    "Which assumption should we test first?", "What is the failure mode you're seeing?", "Let's find a clear way through the problem.",
  ],
  minimal: [
    "What's on your mind?", "Where to begin?", "What are we exploring?", "Let's get started.", "What can I help with?",
    "What's the question?", "Where should we look?", "Ready when you are.", "What matters today?", "Let's begin.",
    "What would you like to know?", "What should we work on?", "Over to you.", "What are you thinking about?", "Shall we start?",
    "What needs figuring out?", "What shall we explore?", "How can I help?", "What are you looking for?", "Let's take a look.",
    "What would be useful?", "What comes to mind?", "Where next?", "What should we untangle?", "What's the focus?",
    "What do you need?", "Let's think it through.", "What would you ask?", "Ready to explore?", "What can we clarify?",
  ],
  thoughtful: [
    "Every good question starts somewhere. What's yours?", "What have you been curious about lately?", "Let's make sense of something together.",
    "What would you like to explore today?", "A thoughtful question can open a useful path.", "What idea has been lingering with you?",
    "Let's give your question the space it needs.", "What would you like to see more clearly?", "What are you trying to connect?",
    "Sometimes a closer look changes the picture. What shall we examine?", "What's something you'd like to understand from first principles?", "Let's work toward a clearer answer.",
    "What feels worth thinking through today?", "Bring a half-formed thought; we can shape it together.", "What question would help you move forward?",
    "Let's follow the details until they make sense.", "What are you hoping will become clearer?", "What are you noticing that you'd like to explore?",
    "A little context can go a long way. What's on your mind?", "Let's take the question one step at a time.", "What would you like to look at from another angle?",
    "What are you hoping to see in a new light?", "Let's turn a hunch into something we can examine.", "What would be helpful to reason through?",
    "Good understanding often begins with one precise question.", "What are you trying to put into words?", "Let's find the thread worth following.",
    "What would you like to untangle carefully?", "What feels unresolved or interesting?", "Let's make the complicated a little clearer.",
  ],
  time: [
    "Good morning. What are we working on?", "Hope your morning is off to a calm start. What's on your mind?", "A new day, and a question to explore.",
    "Good morning. Where shall we begin?", "What would you like to make progress on this morning?", "Hope the day is treating you well. What can I help with?",
    "Good afternoon. What are we looking into?", "Hope your afternoon is going well. What's on your mind?", "What would be useful to work through this afternoon?",
    "A good afternoon for a closer look at something.", "How can I help make this afternoon more productive?", "What question can we take on today?",
    "Settling in for an evening of discovery?", "Good evening. What shall we explore?", "Hope your evening is going smoothly. What would you like to figure out?",
    "A quieter hour can be good for thinking. What's on your mind?", "What would you like to work through tonight?", "Ready to make sense of something this evening?",
    "Good morning, {{name}}. What would you like to explore?", "Good afternoon, {{name}}. What needs your attention?", "Good evening, {{name}}. Where should we start?",
    "A fresh start to the day. What would be useful?", "What would you like to get clear on before the day moves on?", "Let's make a little room for a good question.",
    "What shall we explore in this moment?", "Take a breath and bring me the question on your mind.", "Whenever you're ready, we can begin.",
    "What would make this part of your day easier?", "An open moment for a new idea. What are you thinking about?", "What shall we work through together today?",
  ],
};

const CATEGORY_COPY: Record<GreetingCategory, string> = {
  returning: "Pick up an earlier idea or start somewhere new.",
  new: "Ask a question, explore an idea, or add documents to your workspace.",
  documents: "Ask about your files and follow answers back to their sources.",
  research: "We can examine the question, the evidence, and the details together.",
  technical: "Share the context and constraints; we'll reason through the next step.",
  minimal: "Start with a question, a document, or a thought.",
  thoughtful: "Bring the details you have, and we'll work toward clarity.",
  time: "Take the time you need. Where would you like to begin?",
};

const RECENT_KEY = "ragvion_recent_greetings_v2";
const AUTH_SEEN_KEY = "ragvion_has_opened_workspace";

export function extractFirstName(fullNameOrEmail?: string | null): string {
  if (!fullNameOrEmail) return "";
  const trimmed = fullNameOrEmail.trim();
  if (!trimmed || trimmed.toLowerCase() === "guest") return "";
  const source = trimmed.includes("@") ? trimmed.split("@")[0].replace(/[._-]/g, " ") : trimmed;
  const first = source.trim().split(/\s+/)[0];
  return first ? first.charAt(0).toUpperCase() + first.slice(1) : "";
}

function chooseCategory(hasDocuments: boolean, returning: boolean): GreetingCategory {
  const hour = new Date().getHours();
  if (hasDocuments && Math.random() < 0.58) return "documents";
  if (hour < 11 && Math.random() < 0.22) return "time";
  if (hour >= 16 && Math.random() < 0.22) return "time";
  if (returning && Math.random() < 0.36) return "returning";
  const pool: GreetingCategory[] = ["new", "research", "technical", "minimal", "thoughtful"];
  return pool[Math.floor(Math.random() * pool.length)];
}

/** Call only after hydration and authentication state resolution. */
export function selectDynamicGreeting(params: {
  userName?: string | null;
  isGuest: boolean;
  hasUploadedDocuments?: boolean;
  sessionKey?: string;
}): DynamicGreeting {
  const { userName, isGuest, hasUploadedDocuments = false, sessionKey = "default" } = params;
  const sessionStorageKey = `ragvion_greeting_session_${isGuest ? "guest" : "auth"}_${sessionKey}`;
  if (typeof window !== "undefined") {
    try {
      const cached = window.sessionStorage.getItem(sessionStorageKey);
      if (cached) return JSON.parse(cached) as DynamicGreeting;
    } catch { /* Continue with a fresh greeting if session storage is unavailable. */ }
  }
  let returning = false;
  let recent: string[] = [];
  if (typeof window !== "undefined") {
    try {
      returning = !isGuest && window.localStorage.getItem(AUTH_SEEN_KEY) === "true";
      recent = JSON.parse(window.localStorage.getItem(RECENT_KEY) || "[]");
    } catch {
      recent = [];
    }
  }

  const category = chooseCategory(hasUploadedDocuments, returning);
  const options = GREETINGS[category];
  const available = options.filter((greeting) => !recent.includes(greeting));
  const pool = available.length > 0 ? available : options;
  const selected = pool[Math.floor(Math.random() * pool.length)] || GREETINGS.new[0];
  const nextRecent = [selected, ...recent.filter((item) => item !== selected)].slice(0, 24);
  const firstName = isGuest ? "" : extractFirstName(userName);
  const headline = selected.replace(/,?\s*\{\{name\}\}/g, firstName ? `, ${firstName}` : "").replace(/\s+,/g, ",");

  if (typeof window !== "undefined") {
    try {
      window.localStorage.setItem(RECENT_KEY, JSON.stringify(nextRecent));
      if (!isGuest) window.localStorage.setItem(AUTH_SEEN_KEY, "true");
      window.sessionStorage.setItem(sessionStorageKey, JSON.stringify({ headline, subtext: CATEGORY_COPY[category] }));
    } catch { /* Storage may be unavailable in private browsing. */ }
  }
  return { headline, subtext: CATEGORY_COPY[category] };
}

export function getContextualSuggestedPrompts(
  hasUploadedDocuments: boolean,
  documentNames: string[] = [],
  seed: number = 0
): string[] {
  if (hasUploadedDocuments && documentNames.length > 0) {
    const primaryDoc = documentNames[0];
    const pool = [
      `Summarize ${primaryDoc} and identify its 5 most critical topics`,
      "Compare key findings and methodologies across my active documents",
      "Extract statistics and numerical findings with page citations",
      "What limitations or future recommendations appear in these files?",
      `Explain the technical workflow in ${primaryDoc} step by step`,
      "Trace the evidence for the primary conclusions in my documents",
    ];
    const start = Math.abs(seed) % pool.length;
    return [pool[start], pool[(start + 1) % pool.length], pool[(start + 2) % pool.length]];
  }
  const pool = [
    "How does Ragvion's hybrid retrieval pipeline work?",
    "Explain how reciprocal rank fusion and reranking improve retrieval",
    "What document formats and chunking methods are supported?",
    "Demonstrate document question answering with verified citations",
    "Compare dense vector search with BM25 keyword retrieval",
  ];
  const start = Math.abs(seed) % pool.length;
  return [pool[start], pool[(start + 1) % pool.length], pool[(start + 2) % pool.length]];
}
