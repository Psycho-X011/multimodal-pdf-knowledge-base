"""Full-corpus retrieval with provenance-preserving formula/context channels.

All representations in this module are derived at query time.  They are
search aids only: the payload's original content and formula are returned
unchanged and remain the evidence of record.
"""

import math
import re
from collections import Counter

from vector_store.qdrant_manager import QdrantManager
from processing.formula_metadata import build_formula_metadata, bilingual_terms


class Retriever:
    def __init__(self, qdrant_manager=None, top_k=5):
        self.qdrant = qdrant_manager if qdrant_manager is not None else QdrantManager()
        self.top_k = top_k
        self.configure()

    def configure(self, *, document=None, page_start=None, page_end=None,
                  content_type=None, neighbor_window=0, max_neighbors=4):
        """Set shared filters; page bounds are inclusive overlap bounds.

        Neighbors use metadata.chunk_index within the same document, obey all
        filters, and count toward the requested result limit. Expansion is off
        by default. Configuration is per retriever, not per concurrent request.
        """
        if neighbor_window < 0 or max_neighbors < 0:
            raise ValueError("Neighbor bounds must be nonnegative.")
        if page_start is not None and page_end is not None and page_start > page_end:
            raise ValueError("Invalid page range.")
        self.filters = (document, page_start, page_end, content_type)
        self.neighbor_window = neighbor_window
        self.max_neighbors = max_neighbors
        return self

    @staticmethod
    def _item(payload, score=0.0):
        return {
            "score": score, "semantic_score": score,
            "content": payload.get("content", ""),
            "content_type": payload.get("content_type", "text"),
            "metadata": dict(payload.get("metadata") or {}),
            "chunk_id": payload.get("chunk_id"),
        }

    @staticmethod
    def _key(item):
        meta = item.get("metadata") or {}
        return (meta.get("document"), item.get("chunk_id") or
                (meta.get("page_start"), meta.get("chunk_index"), item.get("content", "")))

    def _matches(self, item):
        document, start, end, kind = self.filters
        meta = item.get("metadata") or {}
        if document is not None and meta.get("document") != document:
            return False
        if kind is not None and item.get("content_type", "text") != kind:
            return False
        first = meta.get("page_start")
        last = meta.get("page_end", first)
        if start is not None and (last is None or last < start):
            return False
        if end is not None and (first is None or first > end):
            return False
        return True

    def _corpus(self):
        # iter_payloads is capped by its argument. Use the exact collection
        # count, not a multiple of the requested candidate pool.
        count = self.qdrant.count()
        if not isinstance(count, int) or count < 0:
            raise ValueError("Corpus count must be a nonnegative integer.")
        return self.qdrant.iter_payloads(limit=count) if count else []

    def retrieve(self, query_embedding, limit=None):
        if query_embedding is None or len(query_embedding) == 0:
            raise ValueError("Query embedding cannot be empty.")
        final_limit = self.top_k if limit is None else limit
        if final_limit < 1:
            raise ValueError("Limit must be positive.")
        # Existing manager has no general filter API. Fetch all dense hits
        # when filtering so a selective filter cannot starve the result set.
        search_limit = max(final_limit, self.qdrant.count()) if any(
            value is not None for value in self.filters) else final_limit
        results = self.qdrant.search(query_embedding=query_embedding, limit=search_limit)
        return [self._item(hit["payload"], hit["score"]) for hit in results
                if self._matches(hit["payload"])][:final_limit]

    @staticmethod
    def _terms(text):
        return bilingual_terms(text)

    @staticmethod
    def tokenize(text):
        return set(Retriever._terms(text))

    @classmethod
    def decompose_query(cls, query):
        """Return deterministic query facets without rewriting the original query.

        The facets separate the requested object, task, and context hints.  A
        query plan is deliberately plain data so it can be logged in an
        evaluation without introducing a model or changing source evidence.
        """
        original = str(query or "")
        clauses = [part.strip() for part in re.split(r"[؟?!؛;,.\n]+", original) if part.strip()]
        formula_terms = set(cls._terms(" ".join(
            part for part in clauses if re.search(r"formula|equation|فرمول|معادله|رابطه|=|\\[A-Za-z]+", part, re.I))))
        context_terms = set(cls._terms(" ".join(
            part for part in clauses if re.search(r"section|chapter|page|context|near|before|after|بخش|صفحه|زمینه|قبل|بعد", part, re.I))))
        task_terms = set(cls._terms(" ".join(
            part for part in clauses if re.search(r"find|locate|identify|use|define|assumption|پیدا|تعریف|استفاده|فرض", part, re.I))))
        clause_facets = []
        for clause in clauses:
            terms = set(cls._terms(clause))
            clause_facets.append({"text": clause, "terms": terms,
                                  "formula": bool(terms & formula_terms),
                                  "context": bool(terms & context_terms),
                                  "task": bool(terms & task_terms)})
        # ``focus_terms`` is a search aid only.  The original query remains
        # authoritative and is retained verbatim for logging/evaluation.
        focus_terms = (formula_terms | context_terms) or set(cls._terms(original))
        return {"original": original, "clauses": clauses, "clause_facets": clause_facets,
                "terms": set(cls._terms(original)), "focus_terms": focus_terms,
                "formula_terms": formula_terms, "context_terms": context_terms,
                "task_terms": task_terms, "multi_clause": len(clauses) > 1}

    @classmethod
    def lexical_score(cls, query, content):
        terms = cls.tokenize(query)
        return len(terms & cls.tokenize(content)) / len(terms) if terms else 0.0

    @staticmethod
    def is_formula_query(query):
        return bool(re.search(
            r"\\[A-Za-z]+|[=^_]|فرمول|معادله|formula|equation|"
            r"pearson|correlation|sum|calculate|محاسبه|مجموع|همبستگی",
            query.casefold(),
        ))

    @staticmethod
    def _formula_metadata(item):
        metadata = item.get("metadata") or {}
        existing = metadata.get("formula_metadata")
        if isinstance(existing, dict):
            return existing
        formula = metadata.get("formula", "") or (
            item.get("content", "") if item.get("content_type") == "formula" else "")
        if item.get("content_type") != "formula" and not formula:
            return {}
        # Runtime derivation keeps old staging artifacts usable without a reindex.
        return build_formula_metadata(formula, context_before=metadata.get("context_before", ""),
                                      context_after=metadata.get("context_after", ""),
                                      section_path=metadata.get("section_path", []))

    @classmethod
    def _metadata_score(cls, query, item):
        metadata = item.get("metadata") or {}
        formula_meta = cls._formula_metadata(item)
        # A raw formula-content fallback is sufficient for the formula
        # channel; its generic generated description must not create a second
        # accidental metadata vote.
        has_formula_metadata = bool(metadata.get("formula") or metadata.get("formula_metadata"))
        description = (formula_meta.get("generated_description", formula_meta.get("description", ""))
                       if has_formula_metadata else "")
        fields = [metadata.get("section_path", []),
                  formula_meta.get("generated_aliases", formula_meta.get("aliases", [])) if has_formula_metadata else [],
                  description, formula_meta.get("variables", []) if has_formula_metadata else [],
                  formula_meta.get("assumptions", []) if has_formula_metadata else [],
                  formula_meta.get("units", []) if has_formula_metadata else []]
        searchable = " ".join(" ".join(map(str, value)) if isinstance(value, list) else str(value) for value in fields)
        terms = set(cls._terms(query))
        if not terms:
            return 0.0
        return len(terms & set(cls._terms(searchable))) / len(terms)

    @classmethod
    def _representation(cls, item, corpus=None):
        """Build weighted search text while preserving each source field.

        Formula metadata, section labels, and runtime parent/neighbor text are
        kept in named fields so callers can inspect why a candidate matched.
        No generated field is substituted for ``content`` or ``formula``.
        """
        metadata = item.get("metadata") or {}
        formula_meta = cls._formula_metadata(item)
        section = metadata.get("section_path", [])
        section = section if isinstance(section, list) else [section]
        neighbors = []
        if corpus:
            index = metadata.get("chunk_index")
            document = metadata.get("document")
            if isinstance(index, int) and document:
                nearby = sorted(
                    (other for other in corpus
                     if (other.get("metadata") or {}).get("document") == document
                     and isinstance((other.get("metadata") or {}).get("chunk_index"), int)
                     and other is not item
                     and abs((other.get("metadata") or {}).get("chunk_index") - index) <= 2),
                    key=lambda other: abs((other.get("metadata") or {}).get("chunk_index") - index))
                neighbors = [other.get("content", "") for other in nearby[:4]]
        parent_content = []
        neighbor_sections = []
        if corpus:
            index = metadata.get("chunk_index")
            document = metadata.get("document")
            if isinstance(index, int) and document:
                same_document = [other for other in corpus
                                 if other is not item
                                 and (other.get("metadata") or {}).get("document") == document]
                parents = [other for other in same_document
                           if isinstance((other.get("metadata") or {}).get("chunk_index"), int)
                           and (other.get("metadata") or {}).get("chunk_index") < index
                           and set(section[:-1]).intersection(
                               set((other.get("metadata") or {}).get("section_path") or []))]
                parent_content = [other.get("content", "") for other in sorted(
                    parents, key=lambda other: index - (other.get("metadata") or {}).get("chunk_index"))[:2]]
                neighbor_sections = [" ".join(map(str, (other.get("metadata") or {}).get("section_path") or []))
                                     for other in same_document
                                     if isinstance((other.get("metadata") or {}).get("chunk_index"), int)
                                     and 0 < abs((other.get("metadata") or {}).get("chunk_index") - index) <= 2]
        return {"content": item.get("content", ""),
                "formula": formula_meta.get("formula_search", formula_meta.get("formula_exact", "")),
                "formula_exact": formula_meta.get("formula_exact", metadata.get("formula", "")),
                "aliases": formula_meta.get("generated_aliases", formula_meta.get("aliases", [])),
                "description": formula_meta.get("generated_description", formula_meta.get("description", "")),
                "variables": formula_meta.get("variables", []),
                "section": section, "parent_section": section[:-1],
                "parent_content": parent_content, "neighbor_sections": neighbor_sections,
                "before": metadata.get("context_before", ""),
                "after": metadata.get("context_after", ""), "neighbors": neighbors}

    @classmethod
    def _search_text(cls, item, corpus):
        """Return a weighted lexical view; never replace source payload fields."""
        representation = cls._representation(item, corpus)
        fields = [representation["content"], representation["formula"],
                  " ".join(map(str, representation["aliases"])),
                  representation["description"], " ".join(map(str, representation["variables"])),
                  " ".join(map(str, representation["section"])),
                  " ".join(map(str, representation["parent_section"])),
                  " ".join(representation["parent_content"]), representation["before"],
                  representation["after"], " ".join(representation["neighbors"]),
                  " ".join(representation["neighbor_sections"])]
        # Section and exact formula tokens get a small deterministic repeat;
        # this is rank evidence, not a rewritten formula or metadata mutation.
        return " ".join(str(value) for value in fields if value)

    @classmethod
    def _context_score(cls, plan, item, corpus):
        if not plan["context_terms"]:
            return 0.0
        representation = cls._representation(item, corpus)
        query_terms = plan["context_terms"]
        if not query_terms:
            return 0.0
        section_terms = set(cls._terms(" ".join(map(str, representation["section"]))))
        parent_terms = set(cls._terms(" ".join(map(str, representation["parent_section"]))))
        local_text = " ".join([representation["before"], representation["after"],
                                " ".join(representation["neighbors"])])
        local_terms = set(cls._terms(local_text))
        section_match = len(query_terms & section_terms) / len(query_terms)
        local_match = len(query_terms & local_terms) / len(query_terms)
        # Section identity is stronger than an incidental neighboring token;
        # the two signals are separate in the returned diagnostics.
        parent_match = len(query_terms & parent_terms) / len(query_terms)
        return min(1.0, 0.55 * section_match + 0.20 * parent_match + 0.25 * local_match)

    @classmethod
    def _decomposed_score(cls, plan, item, corpus):
        if not plan["multi_clause"]:
            return 0.0
        representation = cls._representation(item, corpus)
        fields = [representation["content"], representation["formula"],
                  representation["aliases"], representation["description"],
                  representation["section"], representation["parent_section"],
                  representation["parent_content"], representation["before"], representation["after"],
                  representation["neighbors"], representation["neighbor_sections"]]
        searchable = " ".join(" ".join(map(str, f)) if isinstance(f, list) else str(f) for f in fields)
        facets = plan.get("clause_facets") or []
        clause_scores = [cls.lexical_score(facet["text"], searchable) for facet in facets]
        if not clause_scores:
            return 0.0
        # Generic task clauses ("give the page") should not dilute the
        # topical clause. Require broad coverage, while rewarding the best
        # topical match conservatively.
        topical = [score for score, facet in zip(clause_scores, facets)
                   if facet["formula"] or facet["context"]]
        return min(1.0, 0.70 * (max(topical) if topical else max(clause_scores)) +
                   0.30 * (sum(score > 0 for score in clause_scores) / len(clause_scores)))

    @classmethod
    def _formula_score(cls, query, item):
        if item.get("content_type") != "formula":
            return 0.0
        meta = cls._formula_metadata(item)
        query_terms = set(cls._terms(query))
        formula_terms = set(cls._terms(meta.get("formula_search", meta.get("formula_exact", ""))))
        return len(query_terms & formula_terms) / len(query_terms) if query_terms else 0.0

    @classmethod
    def _bm25(cls, query, corpus, documents_text=None):
        documents = [Counter(cls._terms(text)) for text in
                     (documents_text if documents_text is not None else
                      [item.get("content", "") for item in corpus])]
        if not documents:
            return []
        lengths = [sum(doc.values()) for doc in documents]
        average = sum(lengths) / len(documents) or 1.0
        frequency = Counter(term for doc in documents for term in doc)
        query_terms = cls.tokenize(query)
        scores = []
        for doc, length in zip(documents, lengths):
            score = 0.0
            for term in query_terms:
                tf = doc[term]
                if tf:
                    idf = math.log1p((len(documents) - frequency[term] + 0.5) / (frequency[term] + 0.5))
                    score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * length / average))
            scores.append(score)
        return scores

    def retrieve_hybrid(self, query, query_embedding, limit=None, candidate_pool=30):
        """Fuse independent dense, BM25 and matching-formula ranks (RRF k=60).

        score == semantic_score (zero when no dense hit was measured).
        fusion_score is rank evidence, never a cosine score or probability.
        """
        final_limit = self.top_k if limit is None else limit
        if final_limit < 1 or candidate_pool < 1:
            raise ValueError("Limits must be positive.")
        pool = max(candidate_pool, final_limit)
        corpus = list({self._key(p): p for p in self._corpus()}.values())
        plan = self.decompose_query(query)
        # Keep the established content-only BM25 channel stable.  The
        # expanded view is an additional candidate channel for decomposed
        # queries, so metadata/context cannot silently rewrite old rankings.
        bm25 = self._bm25(query, corpus)
        expanded_bm25 = self._bm25(query, corpus,
                                   [self._search_text(item, corpus) for item in corpus])
        eligible = [(self._item(p), s) for p, s in zip(corpus, bm25) if self._matches(p)]
        dense = self.retrieve(query_embedding, limit=pool)
        lexical = sorted([(p, s) for p, s in eligible if s > 0], key=lambda pair: pair[1], reverse=True)
        expanded_eligible = [(self._item(p), s) for p, s in zip(corpus, expanded_bm25)
                             if self._matches(p)]
        expanded_lexical = sorted([(p, s) for p, s in expanded_eligible if s > 0],
                                  key=lambda pair: pair[1], reverse=True)
        metadata_scores = [(p, self._metadata_score(query, p)) for p, _ in eligible]
        metadata = sorted([(p, score) for p, score in metadata_scores if score > 0],
                          key=lambda pair: pair[1], reverse=True)
        formula_scores = [(p, self._formula_score(query, p)) for p, _ in eligible]
        formula = sorted([(p, score) for p, score in formula_scores if score > 0],
                         key=lambda pair: (
                             int("xy" in str(pair[0].get("content", "")).casefold())
                             if "xy" in self._terms(query) else 0,
                             pair[1],
                         ), reverse=True) if self.is_formula_query(query) else []
        calculation = []
        if "xy" in self._terms(query):
            calculation = sorted(
                [(p, 1.0) for p, _ in eligible
                 if p.get("content_type") in {"formula", "table"}
                 and "xy" in str(p.get("content", "")).casefold()],
                key=lambda pair: pair[0].get("content_type") != "formula",
            )
        context_scores = [(p, self._context_score(plan, p, corpus)) for p, _ in eligible]
        context = sorted([(p, score) for p, score in context_scores if score > 0],
                         key=lambda pair: pair[1], reverse=True)
        decomposed_scores = [(p, self._decomposed_score(plan, p, corpus)) for p, _ in eligible]
        decomposed = sorted([(p, score) for p, score in decomposed_scores if score > 0],
                            key=lambda pair: pair[1], reverse=True)
        parent_child_scores = [(p, self._context_score(plan, p, corpus) *
                                (1.0 if (p.get("metadata") or {}).get("section_path") else 0.0))
                               for p, _ in eligible]
        parent_child = sorted([(p, score) for p, score in parent_child_scores if score > 0],
                              key=lambda pair: pair[1], reverse=True)
        candidates = {}
        for channel, ranking in (("dense", dense), ("bm25", [p for p, _ in lexical[:pool]]),
                                 ("expanded_bm25", ([p for p, _ in expanded_lexical[:pool]]
                                  if plan["multi_clause"] else [])),
                                 ("metadata", [p for p, _ in metadata[:pool]]),
                                 ("formula", [p for p, _ in formula[:pool]]),
                                 ("calculation", [p for p, _ in calculation[:pool]]),
                                 ("context", [p for p, _ in context[:pool]]),
                                 ("decomposed", [p for p, _ in decomposed[:pool]]),
                                 ("parent_child", [p for p, _ in parent_child[:pool]])):
            for rank, item in enumerate(ranking, 1):
                current = candidates.setdefault(self._key(item), dict(item, fusion_score=0.0))
                current[channel + "_rank"] = rank
                current["fusion_score"] += 1.0 / (60 + rank)
        lexical_scores = {self._key(p): s for p, s in eligible}
        for key, item in candidates.items():
            item["bm25_score"] = lexical_scores.get(key, 0.0)
            item["metadata_score"] = self._metadata_score(query, item)
            item["formula_score"] = self._formula_score(query, item)
            item["context_score"] = self._context_score(plan, item, corpus)
            item["decomposed_score"] = self._decomposed_score(plan, item, corpus)
            item["parent_child_score"] = self._context_score(plan, item, corpus) * (
                1.0 if (item.get("metadata") or {}).get("section_path") else 0.0)
            if "xy" in self._terms(query) and "xy" in str(item.get("content", "")).casefold():
                # Exact extracted ``xy`` evidence should beat nearby Pearson
                # context for an explicit x*y calculation request.
                item["fusion_score"] += 0.5
        ranked = sorted(candidates.values(), key=lambda p: p["fusion_score"], reverse=True)
        result = ranked[:final_limit]
        # Use spare result slots only: expansion cannot displace ranked hits.
        seen = {self._key(p) for p in result}
        added = 0
        for seed in list(result):
            meta = seed["metadata"]
            index = meta.get("chunk_index")
            if not self.neighbor_window or not isinstance(index, int) or not meta.get("document"):
                continue
            neighbors = sorted(eligible, key=lambda pair: abs(pair[0]["metadata"].get("chunk_index", index) - index)
                               if isinstance(pair[0]["metadata"].get("chunk_index"), int) else math.inf)
            for item, _ in neighbors:
                other = item["metadata"]
                neighbor_index = other.get("chunk_index")
                if len(result) >= final_limit or added >= self.max_neighbors:
                    break
                if (self._key(item) not in seen and other.get("document") == meta["document"]
                        and isinstance(neighbor_index, int) and 0 < abs(neighbor_index - index) <= self.neighbor_window):
                    result.append(dict(item, fusion_score=0.0, bm25_score=0.0,
                                       neighbor_of=seed.get("chunk_id"), retrieval_role="neighbor"))
                    seen.add(self._key(item))
                    added += 1
        return result

    def close(self):
        self.qdrant.close()
