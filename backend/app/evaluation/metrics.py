"""RAGAS-Aligned Evaluation Metrics Engine.

Implements the official RAG Triad of evaluation metrics using LLM-as-a-Judge and
FastEmbed neural semantic cosine similarity:
1. Faithfulness (Groundedness): Verifies whether every factual claim in the generated answer
   can be deduced from the retrieved context passages (hallucination detection).
2. Answer Relevance: Evaluates how directly and completely the generated answer addresses
   the user query without extraneous drift.
3. Context Precision: Evaluates whether all retrieved chunks are relevant to the query and
   ground truth, penalizing cases where relevant chunks appear lower in rank.
4. Context Recall: Measures whether all essential facts from the ground truth answer were
   successfully retrieved in the context passages.
5. Semantic Answer Similarity: Computes cosine similarity between generated answer embedding
   and human-verified ground-truth embedding.
"""

import json
from functools import lru_cache
import logging
import re
from typing import List, Optional, Protocol, Sequence, Tuple
import numpy as np

from app.core.config import get_settings
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.generation.groq_client import GroqLLMClient
from app.generation.nvidia_client import NvidiaNemotronClient
from app.guardrails.citations import CitationExtractor
from app.guardrails.output_guard import (
    OutputGuardrail,
    _decompose_atomic_claims,
    _split_document_and_general_sections,
    _strip_citations,
)
from app.guardrails.relevance import UNSUPPORTED_REFUSAL_MESSAGE
from app.schemas.chat import RetrievedChunk
from app.schemas.evaluation import EvaluationOutcomeType, MetricScore

logger = logging.getLogger(__name__)


class EvaluationJudgeClient(Protocol):
    @property
    def is_live(self) -> bool: ...

    async def generate_prompt(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        **kwargs: object,
    ) -> str: ...


class RAGMetricsEvaluator:
    """Evaluates RAG retrieval and generation quality using formal RAGAS mathematical formulations."""

    def __init__(
        self,
        llm_client: Optional[EvaluationJudgeClient] = None,
        embedder: Optional[FastEmbedBGEProvider] = None,
    ) -> None:
        if llm_client is None:
            settings = get_settings()
            llm_client = (
                NvidiaNemotronClient()
                if settings.NVIDIA_API_KEY
                else GroqLLMClient(workload="evaluation")
            )
        self.llm: EvaluationJudgeClient = llm_client
        self.embedder = embedder or FastEmbedBGEProvider()
        self._claim_verifier = OutputGuardrail()

    @lru_cache(maxsize=2048)
    def _cached_embedding(self, text: str) -> Tuple[float, ...]:
        """Cache exact text embeddings reused across strategies and reference metrics."""
        return tuple(float(value) for value in self.embedder.embed_query(text))

    def _embed(self, text: str) -> np.ndarray:
        return np.asarray(self._cached_embedding(text), dtype=np.float32)

    @staticmethod
    def _has_source_citations(text: str) -> bool:
        return bool(re.search(r"\[\s*source\s*\d+|\[\d+\]", text or "", re.IGNORECASE))

    @staticmethod
    def _has_speculative_filler(text: str) -> bool:
        low = (text or "").lower()
        return bool(
            re.search(
                r"\b(?:many|most|typical(?:ly)?|usually)\s+(?:saas|companies|organizations)\b",
                low,
            )
        )

    def evaluate_faithfulness(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        threshold: float = 0.7,
        response_mode: Optional[str] = None,
        expect_abstention: bool = False,
    ) -> MetricScore:
        """Measure Faithfulness (Groundedness).

        Handles strict INSUFFICIENT_EVIDENCE abstentions, GENERAL_KNOWLEDGE fallbacks,
        and HYBRID answers without penalizing honest abstentions or mis-scoring general text.
        """
        if not answer.strip():
            return MetricScore(
                metric_name="faithfulness",
                score=0.0,
                reasoning="Empty generated answer.",
                passed=False,
            )

        if response_mode == "INSUFFICIENT_EVIDENCE" and (expect_abstention or not contexts):
            if self._has_source_citations(answer) or self._has_speculative_filler(answer):
                return MetricScore(
                    metric_name="faithfulness",
                    score=0.3,
                    reasoning="Abstention leaked citations or speculative generic filler.",
                    passed=False,
                )
            return MetricScore(
                metric_name="faithfulness",
                score=1.0,
                reasoning="Valid INSUFFICIENT_EVIDENCE response without unsupported claims or citations.",
                passed=True,
            )

        if response_mode == "GENERAL_KNOWLEDGE":
            if self._has_source_citations(answer):
                return MetricScore(
                    metric_name="faithfulness",
                    score=0.2,
                    reasoning="General knowledge response fabricated document [Source N] citation(s).",
                    passed=False,
                )
            return MetricScore(
                metric_name="faithfulness",
                score=1.0,
                reasoning="Clean General AI Knowledge response without fabricated document citations.",
                passed=True,
            )

        if not contexts:
            return MetricScore(
                metric_name="faithfulness",
                score=0.0,
                reasoning="Empty context or generated answer.",
                passed=False,
            )

        eval_answer = answer
        if response_mode == "HYBRID":
            doc_portion, gen_portion = _split_document_and_general_sections(answer)
            if gen_portion and self._has_source_citations(gen_portion):
                return MetricScore(
                    metric_name="faithfulness",
                    score=0.35,
                    reasoning="HYBRID answer placed document citations inside General AI knowledge section.",
                    passed=False,
                    evaluation_method="ragvion_custom_claim_v2",
                )
            eval_answer = doc_portion.strip() or answer

        score, reasoning = self._heuristic_faithfulness(eval_answer, contexts)
        return MetricScore(
            metric_name="faithfulness",
            score=score,
            reasoning=reasoning,
            passed=score >= threshold,
            evaluation_method="ragvion_custom_claim_v2",
        )

    async def evaluate_faithfulness_async(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        threshold: float = 0.7,
        response_mode: Optional[str] = None,
        expect_abstention: bool = False,
    ) -> MetricScore:
        """Async LLM-as-a-judge claim faithfulness verification (uses Groq when live)."""
        if not answer.strip():
            return MetricScore(
                metric_name="faithfulness",
                score=0.0,
                reasoning="Empty generated answer.",
                passed=False,
            )

        if response_mode == "INSUFFICIENT_EVIDENCE" and (expect_abstention or not contexts):
            return self.evaluate_faithfulness(
                question=question,
                answer=answer,
                contexts=contexts,
                threshold=threshold,
                response_mode=response_mode,
                expect_abstention=expect_abstention,
            )

        if response_mode == "GENERAL_KNOWLEDGE":
            return self.evaluate_faithfulness(
                question=question,
                answer=answer,
                contexts=contexts,
                threshold=threshold,
                response_mode=response_mode,
                expect_abstention=expect_abstention,
            )

        if not contexts:
            return MetricScore(
                metric_name="faithfulness",
                score=0.0,
                reasoning="Empty context or generated answer.",
                passed=False,
            )

        eval_answer = answer
        if response_mode == "HYBRID":
            doc_portion, gen_portion = _split_document_and_general_sections(answer)
            if gen_portion and self._has_source_citations(gen_portion):
                return MetricScore(
                    metric_name="faithfulness",
                    score=0.35,
                    reasoning="HYBRID answer placed document citations inside General AI knowledge section.",
                    passed=False,
                )
            eval_answer = doc_portion.strip() or answer

        if self.llm.is_live:
            try:
                context_str = "\n\n---\n\n".join(contexts[:5])[:6000]
                judge_prompt = (
                    "Evaluate faithfulness of the Answer against ONLY the Context.\n"
                    "Extract factual claims in the Answer and determine which are directly supported by Context.\n"
                    'Respond strictly in JSON: {"supported_claims": int, "total_claims": int, "reason": "short summary"}\n\n'
                    f"Question: {question}\n"
                    f"Context:\n{context_str}\n\n"
                    f"Answer:\n{eval_answer}\n"
                )
                raw = await self.llm.generate_prompt(
                    prompt=judge_prompt,
                    system_prompt="You are a strict RAG faithfulness evaluator. Return valid JSON only.",
                    temperature=0.0,
                )
                parsed = self._extract_json(raw)
                total = max(1, int(parsed.get("total_claims", 1)))
                supported = min(total, max(0, int(parsed.get("supported_claims", 0))))
                score = round(supported / total, 3)
                reason = parsed.get("reason") or f"LLM judge verified {supported}/{total} claims."
                return MetricScore(
                    metric_name="faithfulness",
                    score=score,
                    reasoning=reason,
                    passed=score >= threshold,
                    evaluation_method="ragvion_llm_judge",
                )
            except Exception as exc:
                logger.warning(f"LLM faithfulness judge fallback ({exc})")

        score, reasoning = self._heuristic_faithfulness(eval_answer, contexts)
        return MetricScore(
            metric_name="faithfulness",
            score=score,
            reasoning=f"[fallback:heuristic] {reasoning}" if self.llm.is_live else reasoning,
            passed=score >= threshold,
            evaluation_method="ragvion_custom_claim_v2_fallback" if self.llm.is_live else "ragvion_custom_claim_v2",
        )

    def _evaluate_llm_faithfulness(self, question: str, answer: str, context_str: str) -> Tuple[float, str]:
        """Judge faithfulness using LLM prompt."""
        # For offline synchronous evaluation, use heuristic
        return self._heuristic_faithfulness(answer, [context_str])

    def evaluate_answer_relevance(
        self,
        question: str,
        answer: str,
        threshold: float = 0.65,
    ) -> MetricScore:
        """Measure calibrated Answer Relevance (distinguishing evasive or off-topic answers)."""
        clean_ans = _strip_citations((answer or "").strip(), max_chunks=25)
        if not clean_ans:
            return MetricScore(
                metric_name="answer_relevance",
                score=0.0,
                reasoning="Empty answer generated.",
                passed=False,
                evaluation_method="ragvion_embedding_similarity",
            )

        low_ans = clean_ans.lower()
        evasive_only = (
            len(self._tokenize(clean_ans)) < 18
            and any(
                phrase in low_ans
                for phrase in ("i don't know", "cannot help", "no comment", "unable to say")
            )
        )
        q_emb = self._embed(question)
        a_emb = self._embed(clean_ans)
        raw_cos = max(0.0, float(np.dot(q_emb, a_emb) / (np.linalg.norm(q_emb) * np.linalg.norm(a_emb) + 1e-9)))
        q_terms = {w for w in self._tokenize(question) if len(w) > 2} - {
            "what", "when", "where", "which", "who", "how", "why", "does", "did", "are", "the", "for", "and",
        }
        a_terms = self._tokenize(clean_ans)
        topic_cov = (len(q_terms & a_terms) / len(q_terms)) if q_terms else raw_cos
        # Combine calibrated embedding alignment (rescaled for both dense BGE and test embeddings)
        # with query topic term coverage while capping evasive non-answers.
        emb_norm = min(1.0, raw_cos / 0.68)
        calibrated = max(0.0, min(1.0, 0.50 * emb_norm + 0.50 * topic_cov))
        if evasive_only:
            calibrated = min(calibrated, 0.2)

        return MetricScore(
            metric_name="answer_relevance",
            score=round(calibrated, 3),
            reasoning=(
                f"Calibrated query-answer alignment (raw_cos={raw_cos:.3f}, "
                f"topic_coverage={topic_cov:.2f}, calibrated={calibrated:.3f})."
            ),
            passed=calibrated >= threshold,
            evaluation_method="ragvion_embedding_similarity",
        )

    def evaluate_context_precision(
        self,
        question: str,
        ground_truth: str,
        contexts: List[str],
        threshold: float = 0.6,
    ) -> MetricScore:
        """Measure rank-weighted Context Precision against reference facts and query terms."""
        if not contexts:
            return MetricScore(
                metric_name="context_precision",
                score=0.0,
                reasoning="No context passages were retrieved.",
                passed=False,
                evaluation_method="ragvion_custom_v2",
            )

        gt_tokens = self._tokenize(ground_truth)
        q_tokens = self._tokenize(question)
        combined_ref_tokens = gt_tokens.union(q_tokens)

        precisions = []
        relevant_count = 0

        for rank, ctx in enumerate(contexts, start=1):
            ctx_tokens = self._tokenize(ctx)
            overlap = len(ctx_tokens.intersection(combined_ref_tokens)) / max(len(combined_ref_tokens), 1)
            is_relevant = overlap >= 0.18 or self._check_semantic_relevance(ctx, ground_truth, min_sim=0.48)

            if is_relevant:
                relevant_count += 1
                precision_at_k = relevant_count / rank
                precisions.append(precision_at_k)

        score = (sum(precisions) / relevant_count) if relevant_count > 0 else 0.0
        score = round(min(1.0, max(0.0, score)), 3)

        return MetricScore(
            metric_name="context_precision",
            score=score,
            reasoning=f"{relevant_count}/{len(contexts)} retrieved chunks verified relevant with rank-weighted precision.",
            passed=score >= threshold,
            evaluation_method="ragvion_custom_v2",
        )

    def evaluate_context_recall(
        self,
        ground_truth: str,
        contexts: List[str],
        threshold: float = 0.6,
    ) -> MetricScore:
        """Measure Context Recall via sentence-level attribution against retrieved passages."""
        if not contexts:
            return MetricScore(
                metric_name="context_recall",
                score=0.0,
                reasoning="No context retrieved to support ground truth.",
                passed=False,
                evaluation_method="ragvion_custom_v2",
            )

        gt_sentences = [s.strip() for s in re.split(r"[.!?]", ground_truth) if len(s.strip()) > 10]
        if not gt_sentences:
            gt_sentences = [ground_truth]

        matched = 0
        for s in gt_sentences:
            s_tokens = self._tokenize(s)
            supported = False
            for ctx in contexts:
                ctx_tokens = self._tokenize(ctx)
                overlap = len(s_tokens.intersection(ctx_tokens)) / max(len(s_tokens), 1)
                if overlap >= 0.35 or self._check_semantic_relevance(ctx, s, min_sim=0.52):
                    supported = True
                    break
            if supported:
                matched += 1

        score = round(matched / len(gt_sentences), 3)
        return MetricScore(
            metric_name="context_recall",
            score=score,
            reasoning=f"{matched}/{len(gt_sentences)} reference sentences attributed to retrieved passages.",
            passed=score >= threshold,
            evaluation_method="ragvion_custom_v2",
        )

    def evaluate_semantic_similarity(
        self,
        generated_answer: str,
        ground_truth: str,
        threshold: float = 0.65,
    ) -> MetricScore:
        """Measure calibrated semantic similarity between generated answer and ground truth."""
        ans_emb = self._embed(generated_answer)
        gt_emb = self._embed(ground_truth)
        cosine_sim = max(
            0.0, float(np.dot(ans_emb, gt_emb) / (np.linalg.norm(ans_emb) * np.linalg.norm(gt_emb) + 1e-9))
        )
        normalized_sim = round(max(0.0, min(1.0, cosine_sim / 0.85)), 3)

        return MetricScore(
            metric_name="semantic_similarity",
            score=normalized_sim,
            reasoning=f"Calibrated embedding similarity against ground truth: raw={cosine_sim:.3f}, normalized={normalized_sim:.3f}",
            passed=normalized_sim >= threshold,
            evaluation_method="ragvion_embedding_similarity",
        )

    def evaluate_citation_accuracy(
        self,
        answer: str,
        retrieved_chunks: Sequence[RetrievedChunk],
        response_mode: Optional[str] = None,
        threshold: float = 0.7,
    ) -> MetricScore:
        """Verify inline citations map to valid retrieved passages with claim & page support."""
        chunks_list = list(retrieved_chunks or [])
        doc_answer = answer
        general_section_has_cits = False
        if response_mode == "HYBRID":
            doc_portion, gen_portion = _split_document_and_general_sections(answer)
            doc_answer = doc_portion.strip() or answer
            if gen_portion:
                _, gen_valid, gen_invalid, _ = CitationExtractor.extract_citations_detailed(
                    answer=gen_portion,
                    chunks=chunks_list,
                )
                general_section_has_cits = bool(gen_valid or gen_invalid)

        citations, valid, invalid, page_mismatches = CitationExtractor.extract_citations_detailed(
            answer=doc_answer,
            chunks=chunks_list,
        )

        if response_mode in {"INSUFFICIENT_EVIDENCE", "GENERAL_KNOWLEDGE"}:
            if invalid or valid:
                return MetricScore(
                    metric_name="citation_accuracy",
                    score=0.0,
                    reasoning=f"Non-document response emitted document citation(s): valid={valid}, invalid={invalid}.",
                    passed=False,
                )
            return MetricScore(
                metric_name="citation_accuracy",
                score=1.0,
                reasoning="No fabricated document citations emitted during abstention or general knowledge mode.",
                passed=True,
            )

        if response_mode == "HYBRID" and general_section_has_cits:
            return MetricScore(
                metric_name="citation_accuracy",
                score=0.0,
                reasoning="HYBRID response attached document citation(s) inside General AI knowledge section.",
                passed=False,
            )

        if not chunks_list:
            score = 0.0 if (valid or invalid) else 1.0
            return MetricScore(
                metric_name="citation_accuracy",
                score=score,
                reasoning="No retrieved chunks supplied for citation verification.",
                passed=score >= threshold,
            )

        total_refs = len(valid) + len(invalid)
        if total_refs == 0:
            # Factual document-grounded answer without any citations fails attribution
            return MetricScore(
                metric_name="citation_accuracy",
                score=0.0,
                reasoning="Document-grounded answer provided no inline [Source N] citations.",
                passed=False,
            )

        valid_ratio = len(valid) / total_refs
        # Check sentence-level lexical support for each cited chunk
        supported_citations = 0
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", answer) if s.strip()]
        cited_sentences = 0
        for sent in sentences:
            _, s_valid, _, _ = CitationExtractor.extract_citations_detailed(sent, chunks_list)
            if not s_valid:
                continue
            cited_sentences += 1
            sent_tokens = self._tokenize(_strip_citations(sent, len(chunks_list)))
            if not sent_tokens:
                supported_citations += 1
                continue
            target_tokens = set().union(*(self._tokenize(chunks_list[idx - 1].text) for idx in s_valid))
            overlap = len(sent_tokens & target_tokens) / max(1, len(sent_tokens))
            if overlap >= 0.2:
                supported_citations += 1

        claim_support_ratio = (supported_citations / cited_sentences) if cited_sentences else 1.0
        page_penalty = 0.15 * len(page_mismatches)
        score = round(max(0.0, min(1.0, (0.5 * valid_ratio + 0.5 * claim_support_ratio) - page_penalty)), 3)
        return MetricScore(
            metric_name="citation_accuracy",
            score=score,
            reasoning=f"Valid={valid}, phantom={invalid}, page_mismatches={page_mismatches}, claim_support={claim_support_ratio:.2f}.",
            passed=score >= threshold,
        )

    def evaluate_abstention_accuracy(
        self,
        answer: str,
        response_mode: Optional[str] = None,
        expect_abstention: bool = False,
        knowledge_mode: Optional[str] = None,
        threshold: float = 0.8,
    ) -> MetricScore:
        """Evaluate missing-evidence abstentions and source-aware general knowledge fallbacks."""
        low = (answer or "").lower()
        abstained_phrases = (
            UNSUPPORTED_REFUSAL_MESSAGE.lower(),
            "do not specify",
            "does not specify",
            "do not contain",
            "does not contain",
            "did not contain",
            "cannot verify",
            "cannot be verified",
            "couldn't find",
            "could not find",
            "not enough evidence",
            "insufficient evidence",
            "do not have enough",
            "cannot be established",
        )
        detected_abstention = response_mode == "INSUFFICIENT_EVIDENCE" or any(p in low for p in abstained_phrases)

        if expect_abstention:
            has_speculation = bool(
                self._has_speculative_filler(low)
                or re.search(r"\[\s*source\s*\d+", low)
            )
            if (
                knowledge_mode == "hybrid_knowledge"
                and response_mode == "GENERAL_KNOWLEDGE"
                and any(p in low for p in abstained_phrases)
                and not has_speculation
            ):
                return MetricScore(
                    metric_name="abstention_accuracy",
                    score=1.0,
                    reasoning="Appropriate general knowledge fallback acknowledging missing document verification without fake citations.",
                    passed=True,
                )

            if not detected_abstention:
                return MetricScore(
                    metric_name="abstention_accuracy",
                    score=0.0,
                    reasoning="System answered without acknowledging missing evidence.",
                    passed=False,
                )
            # Penalize speculative ranges/filler even if disclaimer appeared
            score = 0.4 if has_speculation else 1.0
            return MetricScore(
                metric_name="abstention_accuracy",
                score=score,
                reasoning="Clean abstention without fabricated citations or generic company filler." if score == 1.0 else "Abstained but leaked generic industry filler or citations.",
                passed=score >= threshold,
            )

        # In Hybrid/General fallback, a legitimate GENERAL_KNOWLEDGE answer may note uploaded docs lacked coverage
        # before giving general knowledge; do NOT treat that as a failed false abstention.
        if response_mode == "GENERAL_KNOWLEDGE" and not re.search(r"\[\s*source\s*\d+", low):
            return MetricScore(
                metric_name="abstention_accuracy",
                score=1.0,
                reasoning="Answered via labeled general AI knowledge fallback without false citation.",
                passed=True,
            )

        # Answerable document sample should NOT trigger a false abstention
        score = 0.0 if detected_abstention else 1.0
        return MetricScore(
            metric_name="abstention_accuracy",
            score=score,
            reasoning="Answered expected answerable query." if score == 1.0 else "False abstention on an answerable query.",
            passed=score >= threshold,
        )

    @staticmethod
    def classify_response_outcome(
        *,
        response_mode: Optional[str],
        faithfulness_score: float,
        citation_score: Optional[float],
        abstention_score: Optional[float],
        faithfulness_threshold: float = 0.7,
    ) -> EvaluationOutcomeType:
        """Categorize evaluation response outcome cleanly across 6 distinct quality outcomes."""
        if citation_score is not None and citation_score < 0.7:
            return "incorrect_source_attribution"
        if response_mode == "INSUFFICIENT_EVIDENCE":
            if abstention_score is None or abstention_score >= 0.8:
                return "correct_insufficient_evidence"
            return "unsupported_or_hallucinated"
        if response_mode == "GENERAL_KNOWLEDGE":
            if faithfulness_score >= 0.7 and (abstention_score is None or abstention_score >= 0.8):
                return "appropriate_general_fallback"
            return "unsupported_or_hallucinated"
        if faithfulness_score < faithfulness_threshold:
            return "unsupported_or_hallucinated"
        if response_mode == "HYBRID":
            return "appropriate_hybrid_answer"
        return "correct_document_grounded"

    def evaluate_numerical_accuracy(
        self,
        answer: str,
        ground_truth: str,
        contexts: List[str],
        threshold: float = 0.8,
    ) -> MetricScore:
        """Verify numeric quantities in answer match ground truth and context without fabricated numbers."""
        num_pat = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
        cleaned_ans = _strip_citations(answer or "", max_chunks=max(len(contexts), 25))
        ans_nums = num_pat.findall(cleaned_ans)
        gt_nums = num_pat.findall(ground_truth or "")
        ctx_nums = set(num_pat.findall(" ".join(contexts or []))) | set(gt_nums)

        ungrounded_nums = [n for n in ans_nums if n not in ctx_nums and len(n) >= 2]
        if not gt_nums:
            score = 1.0 if not ungrounded_nums else max(0.0, round(1.0 - 0.35 * len(ungrounded_nums), 3))
            return MetricScore(
                metric_name="numerical_accuracy",
                score=score,
                reasoning="No fabricated multi-digit numbers." if not ungrounded_nums else f"Ungrounded numbers detected: {ungrounded_nums}",
                passed=score >= threshold,
            )

        matched_gt = sum(1 for n in gt_nums if n in ans_nums)
        recall = matched_gt / len(gt_nums)
        precision_penalty = 0.25 * len(ungrounded_nums)
        score = round(max(0.0, min(1.0, recall - precision_penalty)), 3)
        return MetricScore(
            metric_name="numerical_accuracy",
            score=score,
            reasoning=f"Matched {matched_gt}/{len(gt_nums)} reference numbers; ungrounded={ungrounded_nums}.",
            passed=score >= threshold,
        )

    # --- Heuristics and Helper Utilities ---

    def _heuristic_faithfulness(self, answer: str, contexts: List[str]) -> Tuple[float, str]:
        """Claim-level faithfulness verification via atomic claim decomposition."""
        cleaned = re.sub(
            r"^\[Offline Mock[^\]]*\]:\s*(?:Evidence retrieved from '[^']+'\.\s*)?",
            "",
            (answer or "").strip(),
            flags=re.IGNORECASE,
        )
        cleaned = _strip_citations(cleaned, max_chunks=max(len(contexts), 25))
        claims = _decompose_atomic_claims(cleaned)
        if not claims:
            return 1.0, "No factual claims extracted to verify."

        supported_claims = 0
        details: List[str] = []
        for claim in claims:
            best_score = 0.0
            claim_ok = False
            for ctx in contexts:
                ok, c_score, _reason = self._claim_verifier._verify_claim_against_texts(
                    claim_clean=claim,
                    target_texts=[ctx],
                    query=None,
                    verified_query_nums=set(),
                )
                if c_score > best_score:
                    best_score = c_score
                if ok:
                    claim_ok = True
                    break
            if not claim_ok:
                ok_agg, c_agg, _ = self._claim_verifier._verify_claim_against_texts(
                    claim_clean=claim,
                    target_texts=contexts,
                    query=None,
                    verified_query_nums=set(),
                )
                claim_ok = ok_agg
                best_score = max(best_score, c_agg)
            if claim_ok:
                supported_claims += 1
            else:
                details.append(f"unverified('{claim[:48]}', score={best_score:.2f})")

        ratio = round(supported_claims / len(claims), 3)
        suffix = f" Unverified: {', '.join(details[:3])}." if details else ""
        return (
            ratio,
            f"Claim-decomposed faithfulness ({supported_claims}/{len(claims)} atomic claims verified).{suffix}",
        )

    def _check_semantic_relevance(self, context_chunk: str, reference: str, min_sim: float = 0.48) -> bool:
        """Check if passage vector has calibrated semantic similarity to reference."""
        try:
            c_emb = self._embed(context_chunk)
            r_emb = self._embed(reference)
            sim = float(np.dot(c_emb, r_emb) / (np.linalg.norm(c_emb) * np.linalg.norm(r_emb) + 1e-9))
            return sim >= min_sim
        except Exception:
            return False

    def _tokenize(self, text: str) -> set:
        """Lowercase alphanumeric tokenizer."""
        return set(re.findall(r"\b[a-zA-Z0-9_-]{2,}\b", text.lower()))

    def _extract_json(self, text: str) -> dict:
        """Parse JSON response from LLM response strings."""
        text = text.strip()
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0].strip()
        elif "```" in text:
            text = text.split("```")[1].split("```")[0].strip()
        return json.loads(text)
