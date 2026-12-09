"""Bounded grounded answering. Analysis and MCP provider selection stay separate."""

import os
import time

from intelligence.embedding_manager import EmbeddingManager
from intelligence.retriever import Retriever
from intelligence.decision_engine import DecisionEngine
from llm.context_builder import ContextBuilder
from llm.prompt_builder import PromptBuilder
from llm.llm_factory import create_llm_provider
from llm.evidence_gate import EvidenceGate
from llm.answer_validator import AnswerValidator
from vector_store.qdrant_manager import QdrantManager


class RAGPipeline:
    MIN_EVIDENCE_SCORE = 0.45
    RETRY_MULTIPLIER = 2

    def __init__(self, top_k=5, provider_env="ANALYSIS_LLM_PROVIDER"):
        self.embedding_manager = EmbeddingManager(model_name="BAAI/bge-m3")
        self.qdrant = QdrantManager(
            storage_path=os.getenv("RAG_VECTOR_DB_PATH", "data/vector_db"),
            collection_name=os.getenv("RAG_COLLECTION_NAME", "pdf_knowledge_base"),
            vector_size=self.embedding_manager.dimension,
        )
        self.retriever = Retriever(qdrant_manager=self.qdrant, top_k=top_k)
        self.retrieval_mode = os.getenv("RAG_RETRIEVAL_MODE", "").strip().lower()
        self.context_builder = ContextBuilder()
        self.prompt_builder = PromptBuilder()
        self.evidence_gate = EvidenceGate()
        self.llm = create_llm_provider(provider_env=provider_env)
        self.reranker = None

    def _get_reranker(self):
        """Lazily configure the verified local cross-encoder for high accuracy."""
        if self.reranker is not None:
            return self.reranker
        from intelligence.reranker import LocalReranker, DEFAULT_MODEL

        model_name = os.getenv("RAG_RERANKER_MODEL_PATH", "").strip()
        if not model_name:
            local_path = ".models/bge-reranker-v2-m3"
            model_name = local_path if os.path.isdir(local_path) else DEFAULT_MODEL
        requested_device = os.getenv("RAG_RERANKER_DEVICE", "mps").strip().lower()
        if requested_device not in {"mps", "cpu"}:
            requested_device = "mps"
        self.reranker = LocalReranker().configure(
            enabled=True,
            model_name=model_name,
            device=requested_device,
            candidate_pool=50,
            allow_download=False,
        )
        return self.reranker

    def ask(self, question, *, answer_mode="pdf_first", document=None, profile="balanced"):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")
        answer_mode = answer_mode.strip().lower().replace(" ", "_")
        if answer_mode not in {"pdf_only", "pdf_first", "general"}:
            raise ValueError("answer_mode must be pdf_only, pdf_first, or general")
        if profile not in DecisionEngine.PROFILES:
            raise ValueError("profile must be fast, balanced, or high_accuracy")
        if document is not None and (not isinstance(document, str) or not document.strip()):
            raise ValueError("document must be a nonempty exact document name")
        started = time.perf_counter()
        decision = DecisionEngine().decide(question, profile)
        configured_mode = getattr(self, "retrieval_mode", "")
        if configured_mode in {"semantic", "hybrid", "hybrid_formula_aware"}:
            decision["retrieval"] = configured_mode
        decision["outcome"] = {"retrieval_methods": [], "reranking": "not_requested", "answer_action": None}
        chunks = []
        attempts = 0
        top_k = min(50, max(1, int(self.retriever.top_k)))
        gate = getattr(self, "evidence_gate", EvidenceGate())
        retrieval_started = time.perf_counter()
        if answer_mode != "general":
            for attempt in range(decision["max_retrieval_attempts"]):
                query = question if attempt == 0 else self.build_retry_query(question)
                embedding = self.embedding_manager.model.encode(query, normalize_embeddings=True, convert_to_numpy=True).tolist()
                limit = min(100, top_k * (self.RETRY_MULTIPLIER ** attempt))
                if document is not None:
                    # Keep document isolation while retaining the configured
                    # hybrid/formula-aware channels. The old direct Qdrant
                    # path made Persian formula queries semantic-only.
                    if decision["retrieval"].startswith("hybrid") and hasattr(self.retriever, "retrieve_hybrid"):
                        self.retriever.configure(document=document)
                        batch = self.retriever.retrieve_hybrid(
                            query, embedding, limit=limit,
                            candidate_pool=decision["candidate_pool"],
                        )
                        method = decision["retrieval"] + "_document"
                    else:
                        # Server-side filtering: unrelated documents cannot
                        # crowd out this partition in semantic mode.
                        results = self.retriever.qdrant.search_document(embedding, document, limit=limit)
                        batch = [{**r["payload"], "score": r["score"]} for r in results]
                        method = "semantic_document"
                elif decision["retrieval"].startswith("hybrid") and hasattr(self.retriever, "retrieve_hybrid"):
                    batch = self.retriever.retrieve_hybrid(query, embedding, limit=limit, candidate_pool=decision["candidate_pool"])
                    method = decision["retrieval"]
                else:
                    batch = self.retriever.retrieve(embedding, limit=limit)
                    method = "semantic"
                attempts += 1
                decision["outcome"]["retrieval_methods"].append(method)
                chunks = self.merge_results(chunks, batch[:limit])[:100]
                if gate.assess(question, chunks)["status"] == "sufficient":
                    break
        if decision["reranking"] and chunks:
            try:
                reranker = self._get_reranker()
                chunks = reranker.rerank(question, chunks, final_k=min(len(chunks), 50))
                decision["outcome"]["reranking"] = (
                    "local_cross_encoder" if reranker.loaded else "unavailable"
                )
                if not reranker.loaded:
                    decision["outcome"]["reranking_error"] = reranker.unavailable_reason
            except (ImportError, RuntimeError, ValueError, TypeError) as exc:
                decision["outcome"]["reranking"] = "unavailable"
                decision["outcome"]["reranking_error"] = type(exc).__name__
        retrieval_seconds = time.perf_counter() - retrieval_started
        retrieval_count = len(chunks)
        # Only evidence actually visible to generation may be cited or validated.
        selector = self.context_builder if hasattr(self.context_builder, "select") else ContextBuilder()
        # Candidate retrieval may inspect a larger pool, but generation and
        # citations must remain bounded to the highest-ranked evidence.
        chunks = selector.select(chunks[:max(5, top_k)])
        chunks = [{**c, "evidence_id": ContextBuilder.evidence_id(c)} for c in chunks]
        report = gate.assess(question, chunks)
        status = ("pdf_supported" if report["status"] == "sufficient" else
                  "partial_pdf_and_general" if chunks else "general_fallback")
        validator = AnswerValidator()
        generation_started = time.perf_counter()
        correction_attempts = 0
        draft_report = None
        if answer_mode == "pdf_only":
            # Syntax checks cannot prove generated claims. Strict mode returns only
            # verbatim cited evidence (or abstains), never a speculative synthesis.
            supported = [c for c in chunks if ContextBuilder.citation(c) and gate.score(c) >= self.MIN_EVIDENCE_SCORE]
            if report["status"] != "sufficient":
                supported = []
            chunks = supported
            answer = self.excerpts(chunks) if chunks else "Insufficient PDF evidence to answer this question."
            status = "pdf_supported" if chunks else "insufficient_evidence"
            action = "extractive" if chunks else "abstained"
        else:
            context = self.context_builder.build(chunks)
            prompt = self.prompt_builder.build(question=question, context=context, grounding_status=status)
            answer = self.llm.generate(prompt) or ""
            require_formula = report["formula_required"] and report["formula_available"]
            draft_report = validator.validate(answer, chunks, require_citations=bool(chunks), require_formulas=require_formula)
            for _ in range(decision["max_answer_corrections"]):
                if draft_report["valid"]:
                    break
                correction_attempts += 1
                answer = self.llm.generate(prompt + "\nCORRECTION REQUIRED: " + ", ".join(draft_report["errors"]) + "\nUse [E-...] citations from context and copy required formulas verbatim. Return a corrected answer.\nPREVIOUS ANSWER:\n" + answer) or ""
                draft_report = validator.validate(answer, chunks, require_citations=bool(chunks), require_formulas=require_formula)
            action = "generated" if draft_report["valid"] else "partition_fallback"
            if not draft_report["valid"]:
                # Discard the rejected draft; do not launder it into a general section.
                answer = self.excerpts([c for c in chunks if ContextBuilder.citation(c)])
                answer += "\n\nGeneral knowledge:\nNo validated general answer is available."
            elif status == "partial_pdf_and_general":
                # A mixed draft cannot be deterministically partitioned by entailment.
                answer = self.excerpts([c for c in chunks if ContextBuilder.citation(c)]) + "\n\nGeneral knowledge:\nNo independently verified general answer is available."
                action = "partition_fallback"
            answer = self.label_answer(answer, status)
        validation = validator.validate(answer, chunks, require_citations=bool(chunks), require_formulas=report["formula_required"] and bool(chunks))
        validation["draft_report"] = draft_report
        validation["output_kind"] = action
        decision["outcome"]["answer_action"] = action
        decision["outcome"]["retrieval_attempts"] = attempts
        decision["outcome"]["answer_corrections"] = correction_attempts
        sources = [{"score": c.get("score", 0), "metadata": c.get("metadata") or {}, "chunk_id": c.get("chunk_id"), "evidence_id": c["evidence_id"], "citation": ContextBuilder.citation(c)} for c in chunks]
        return {
            "question": question, "answer": answer, "answer_mode": answer_mode,
            "document": document, "profile": profile, "grounding_status": status,
            "retrieval_attempts": attempts, "retrieval_retry": attempts > 1,
            "retrieval_count": retrieval_count,
            "citation_count": len(validation["cited_evidence_ids"]),
            "answer_correction_attempts": correction_attempts,
            "evidence_report": report, "validation_report": validation,
            "decision": decision, "sources": sources,
            "timing": {"retrieval_seconds": retrieval_seconds,
                       "generation_seconds": time.perf_counter() - generation_started,
                       "total_seconds": time.perf_counter() - started},
        }

    @staticmethod
    def excerpts(chunks):
        return "PDF-supported information:\n" + ("\n\n".join(
            f"[{ContextBuilder.evidence_id(c)}] [{ContextBuilder.citation(c)}]\n{c['content']}" for c in chunks
        ) or "Insufficient citable PDF evidence.")

    @classmethod
    def has_sufficient_evidence(cls, chunks):
        return any(c.get("content", "").strip() and EvidenceGate.score(c) >= cls.MIN_EVIDENCE_SCORE for c in chunks or [])

    @staticmethod
    def build_retry_query(question):
        return f"{question}\nFocus on the exact PDF wording, formula, variable definitions, assumptions, boundary conditions, special cases, and units."

    @staticmethod
    def merge_results(primary, retry):
        merged = {}
        for chunk in (primary or []) + (retry or []):
            key = ContextBuilder.evidence_id(chunk)
            if key not in merged or EvidenceGate.score(chunk) > EvidenceGate.score(merged[key]):
                merged[key] = chunk
        return sorted(merged.values(), key=EvidenceGate.score, reverse=True)

    @staticmethod
    def label_answer(answer, grounding_status):
        if grounding_status == "general_fallback" and not answer.startswith("General knowledge fallback:"):
            return f"General knowledge fallback:\n{answer}"
        if grounding_status == "partial_pdf_and_general":
            return "PDF-supported information and clearly labeled general knowledge:\n" + answer
        return answer

    def close(self):
        if self.reranker is not None:
            self.reranker.close()
            self.reranker = None
        self.qdrant.close()
        self.llm.close()
