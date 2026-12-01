export type ThinkingStatusGroup =
  | "understanding"
  | "retrieval"
  | "context"
  | "analysis"
  | "generation"
  | "validation"
  | "neutral";

// Keep the vocabulary grouped by work that the stream can report. The arrays can
// grow independently as the backend adds more granular status events.
export const THINKING_STATUS_MESSAGES: Record<ThinkingStatusGroup, string[]> = {
  understanding: [
    "Understanding your request...",
    "Thinking through your question...",
    "Considering your question and context...",
    "Working out the best approach...",
    "Getting a clear read on what you need...",
    "Making sense of your question...",
    "Reviewing the key points...",
    "Finding the right way to help...",
    "Taking your request into account...",
    "Working through your question...",
    "Looking at what matters most...",
    "Getting oriented to your request...",
  ],
  retrieval: [
    "Searching your documents...",
    "Looking for relevant passages...",
    "Finding information related to your question...",
    "Checking the available sources...",
    "Looking through your files...",
    "Retrieving useful passages...",
    "Finding the most relevant information...",
    "Searching for supporting details...",
    "Reviewing matching passages...",
    "Looking for helpful source material...",
    "Gathering relevant information...",
    "Checking what your documents say...",
    "Ranking the most relevant passages...",
  ],
  context: [
    "Organizing the relevant evidence...",
    "Bringing the useful passages together...",
    "Putting the source material in context...",
    "Sorting through the supporting details...",
    "Lining up the relevant information...",
    "Pulling the key points together...",
    "Connecting the useful details...",
    "Preparing the evidence for your answer...",
    "Reviewing the information in context...",
    "Gathering the strongest supporting points...",
    "Making room for the relevant details...",
    "Bringing the important context together...",
  ],
  analysis: [
    "Working through the details...",
    "Examining the evidence...",
    "Putting the pieces together...",
    "Checking how the details fit...",
    "Considering the supporting information...",
    "Connecting the information...",
    "Looking at the evidence closely...",
    "Weighing the relevant details...",
    "Working out what the sources show...",
    "Building a clear explanation...",
    "Reviewing the reasoning...",
    "Making sense of the evidence...",
  ],
  generation: [
    "Preparing your answer...",
    "Putting together a clear response...",
    "Writing this out carefully...",
    "Formulating the final response...",
    "Shaping the answer around your question...",
    "Bringing the response together...",
    "Putting the key points into words...",
    "Working through the response...",
    "Finding a clear way to explain this...",
    "Drafting a helpful answer...",
    "Making the response easy to follow...",
    "Getting the wording right...",
  ],
  validation: [
    "Checking the supporting evidence...",
    "Reviewing the answer against its sources...",
    "Making sure the details line up...",
    "Checking that the response is supported...",
    "Reviewing the source connections...",
    "Giving the evidence another look...",
    "Checking the answer's key details...",
    "Confirming the supporting passages...",
    "Reviewing the response for consistency...",
    "Making sure the sources support the answer...",
    "Checking the final details...",
    "Taking one more look at the evidence...",
  ],
  neutral: [
    "Working through your request...",
    "Preparing a response...",
    "Thinking this through...",
    "Putting the details together...",
    "Finding a helpful way forward...",
    "Working on your answer...",
    "Considering the next step...",
    "Putting together a response...",
    "Reviewing your question...",
    "Getting your answer ready...",
    "Taking a closer look...",
    "Working through the information...",
  ],
};

const STAGE_GROUPS: Record<string, ThinkingStatusGroup> = {
  request_received: "understanding",
  query_routing: "understanding",
  query_processing: "understanding",
  embedding: "retrieval",
  retrieving: "retrieval",
  retrieval: "retrieval",
  reranking: "retrieval",
  bm25_retrieval: "retrieval",
  hybrid_retrieval: "retrieval",
  context_assembly: "context",
  context_assembled: "context",
  reasoning: "analysis",
  analyzing: "analysis",
  generating: "generation",
  generation: "generation",
  grounding_validation: "validation",
  output_guard: "validation",
  validation: "validation",
};

const STAGE_MESSAGE_INDEX: Record<string, number> = {
  query_processing: 2,
  reranking: 12,
};

export function getThinkingStatusGroup(stageId?: string | null): ThinkingStatusGroup {
  if (!stageId) return "neutral";
  return STAGE_GROUPS[stageId.trim().toLowerCase()] || "neutral";
}

export function getThinkingStatusIndex(stageId?: string | null): number {
  if (!stageId) return 0;
  return STAGE_MESSAGE_INDEX[stageId.trim().toLowerCase()] || 0;
}
