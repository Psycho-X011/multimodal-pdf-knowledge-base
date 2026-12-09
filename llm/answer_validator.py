"""Bounded, deterministic validation of claims made in an answer."""

import json
import os
import re
from urllib.parse import urlparse

from llm.context_builder import ContextBuilder

_NUMBER_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?(?:\s*[eE][-+]?\d+)?")
_UNIT_RE = re.compile(r"(?<![\w])(?:%|°[CFK]|(?:k|m|c|µ|μ|n|M)?(?:g|kg|m|s|A|K|mol|cd|Hz|N|Pa|J|W|V|F|Ω|ohm|L|l|min|h|rad)(?:\s*/\s*(?:k|m|c|µ|μ|n|M)?(?:g|kg|m|s|A|K|mol|cd|Hz|N|Pa|J|W|V|F|Ω|ohm|L|l|min|h|rad))?)(?![\w])", re.I)
_CITATION_RE = re.compile(r"\[(E-[^\]\s]+)\]")
_HUMAN_CITATION_RE = re.compile(r"\[([^\[\]\n]+, pp?\. [^\]\n]+)\]")
_ASSUMPTION_RE = re.compile(r"\b(assum(?:e|es|ed|ption)|provided that|under the|if)\b|فرض|با فرض", re.I)


class AnswerValidator:
    """Validate provenance and claim details without changing legacy behavior."""

    @staticmethod
    def formulas(chunks):
        formulas = []
        for chunk in chunks or []:
            value = (chunk.get("metadata") or {}).get("formula")
            if not value and chunk.get("content_type") == "formula":
                content = chunk.get("content", "")
                match = re.search(r"Formula \(LaTeX\):\n(.*?)(?:\n(?:Context after formula:|Assumption:|Boundary condition:)|$)", content, re.S)
                value = match.group(1).rstrip("\n") if match else content
            if value and value not in formulas:
                formulas.append(value)
        return formulas

    @staticmethod
    def _numbers(text):
        return {m.replace(",", ".").replace(" ", "") for m in _NUMBER_RE.findall(text or "")}

    @staticmethod
    def _units(text):
        units = set()
        for match in _UNIT_RE.finditer(text or ""):
            # Single-letter symbols also occur as variables (for example ``v``).
            # Treat a symbol as a unit only when it follows a numeric value.
            if re.search(r"\d\s*$", (text or "")[:match.start()]):
                units.add(match.group().casefold().replace(" ", ""))
        return units

    @staticmethod
    def _claims(answer):
        claims = []
        pending_ids = []
        pending_human = []
        for raw in re.split(r"(?<=[.!?؟])\s+|\n+", answer or ""):
            text = raw.strip()
            if not text:
                continue
            evidence_ids = sorted(set(_CITATION_RE.findall(text)))
            human_citations = _HUMAN_CITATION_RE.findall(text)
            clean = _CITATION_RE.sub("", text)
            clean = _HUMAN_CITATION_RE.sub("", clean).strip(" \t-:;")
            if not clean:
                pending_ids = sorted(set(pending_ids) | set(evidence_ids))
                pending_human.extend(human_citations)
                continue
            evidence_ids = sorted(set(pending_ids) | set(evidence_ids))
            human_citations = pending_human + human_citations
            pending_ids = []
            pending_human = []
            if clean:
                claims.append({
                    "text": clean,
                    "evidence_ids": evidence_ids,
                    "human_citations": human_citations,
                    "numeric_values": sorted(AnswerValidator._numbers(clean)),
                    "units": sorted(AnswerValidator._units(clean)),
                    "assumptions": bool(_ASSUMPTION_RE.search(clean)),
                    "semantic_entailment": None,
                })
        return claims

    @staticmethod
    def _local_ollama_config():
        host = (os.getenv("ANSWER_VALIDATOR_OLLAMA_HOST") or os.getenv("OLLAMA_HOST") or "").strip()
        model = (os.getenv("ANSWER_VALIDATOR_OLLAMA_MODEL") or os.getenv("OLLAMA_MODEL") or "").strip()
        if not host or not model:
            return None
        parsed = urlparse(host if "://" in host else "http://" + host)
        return (host, model) if parsed.hostname in {"localhost", "127.0.0.1", "::1"} else None

    @staticmethod
    def _ollama_result(response):
        if isinstance(response, dict):
            content = response.get("message", {}).get("content", response.get("content", ""))
        else:
            message = getattr(response, "message", response)
            content = getattr(message, "content", "")
        try:
            data = json.loads(content)
        except (TypeError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _semantic_check(self, claims, evidence, client=None, model=None, max_claims=8, max_chars=12000):
        if client is None:
            config = self._local_ollama_config()
            if not config:
                return {"status": "not_configured", "verified": False, "checked": 0}
            try:
                import ollama
                client = ollama.Client(host=config[0])
                model = model or config[1]
            except (ImportError, OSError, TypeError, ValueError):
                return {"status": "unavailable", "verified": False, "checked": 0}
        selected = claims[: max(0, min(int(max_claims), 8))]
        evidence_text = "\n\n".join(f"[{ContextBuilder.evidence_id(c)}] {c.get('content', '')}" for c in evidence)[:max_chars]
        payload = {
            "claims": [{"index": i, "text": c["text"], "evidence_ids": c["evidence_ids"]} for i, c in enumerate(selected)],
            "evidence": evidence_text,
            "instruction": "Return JSON only: {\"entailed\":[true|false,...]}. Decide semantic entailment from evidence, never keyword overlap.",
        }
        try:
            response = client.chat(model=model or "", messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}], options={"temperature": 0})
            parsed = self._ollama_result(response)
            values = parsed.get("entailed") if parsed else None
            if not isinstance(values, list) or len(values) != len(selected) or not all(isinstance(v, bool) for v in values):
                return {"status": "invalid_response", "verified": False, "checked": 0}
            for claim, value in zip(selected, values):
                claim["semantic_entailment"] = value
            return {"status": "verified", "verified": all(values), "checked": len(values)}
        except Exception as exc:  # provider failures must not break answer validation
            return {"status": "error", "verified": False, "checked": 0, "error": type(exc).__name__}

    def validate(self, answer, chunks, require_citations=True, require_formulas=False, *, question=None,
                 semantic=False, semantic_client=None, semantic_model=None, require_numeric_support=True,
                 require_units=True, require_assumptions=False, max_semantic_claims=8, max_semantic_chars=12000):
        chunks = list(chunks or [])
        allowed = {ContextBuilder.evidence_id(c) for c in chunks}
        citations = {ContextBuilder.citation(c) for c in chunks} - {None}
        cited = _CITATION_RE.findall(answer or "")
        errors = []
        if not isinstance(answer, str) or not answer.strip():
            errors.append("empty_answer")
        if set(cited) - allowed:
            errors.append("unknown_evidence_id")
        for citation in _HUMAN_CITATION_RE.findall(answer or ""):
            if citation not in citations:
                errors.append("unknown_document_citation")
        if require_citations and chunks and not cited:
            errors.append("missing_evidence_citation")
        missing = [f for f in self.formulas(chunks) if f not in (answer or "")] if require_formulas else []
        if missing:
            errors.append("exact_formula_missing")

        claims = self._claims(answer)
        evidence_by_id = {ContextBuilder.evidence_id(c): c for c in chunks}
        has_answer_assumption = any(claim["assumptions"] for claim in claims)
        for claim in claims:
            sources = [evidence_by_id[eid] for eid in claim["evidence_ids"] if eid in evidence_by_id]
            source_text = "\n".join(c.get("content", "") for c in sources)
            if require_citations and chunks and not claim["evidence_ids"]:
                errors.append("claim_missing_citation")
            if claim["numeric_values"] and require_numeric_support and sources and not set(claim["numeric_values"]).issubset(self._numbers(source_text)):
                errors.append("numeric_value_not_supported")
            if claim["units"] and require_units and sources and not set(claim["units"]).issubset(self._units(source_text)):
                errors.append("unit_not_supported")
            if require_assumptions and _ASSUMPTION_RE.search(source_text) and not has_answer_assumption:
                errors.append("assumption_missing")

        semantic_report = {"status": "not_requested", "verified": False, "checked": 0}
        if semantic:
            semantic_report = self._semantic_check(claims, chunks, semantic_client, semantic_model, max_semantic_claims, max_semantic_chars)
            errors.append("claim_not_entailed" if semantic_report["status"] == "verified" and not semantic_report["verified"] else "semantic_unverified") if semantic_report["status"] != "verified" or not semantic_report["verified"] else None
        return {
            "valid": not errors, "errors": sorted(set(errors)), "cited_evidence_ids": sorted(set(cited) & allowed),
            "missing_formulas": missing, "claims": claims, "semantic_verified": bool(semantic_report["verified"]),
            "semantic_report": semantic_report,
            "scope": "Claim-level citation allowlist, exact formulas, numeric values, units and assumptions; semantic entailment only via bounded local Ollama when explicitly configured.",
        }
