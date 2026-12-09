"""Safe extractor routing with explicit provenance for every mode."""

from copy import deepcopy
from difflib import SequenceMatcher

from extraction.extractor_factory import create_extractor
from extraction.pdf_reconciliation import reconcile_with_pdf
from extraction.schema_normalizer import to_pages


class ExtractionRouter:
    ROUTER_VERSION = "v24-pdf-evidence-1"

    def __init__(self, processed_root="data/staging_v23_extraction"):
        self.processed_root = processed_root

    def extract(self, pdf_path, mode="mineru", *, page_range=None,
                docling_options=None):
        mode = mode.lower().strip()
        requested_mode = mode
        if mode == "auto":
            mode = "hybrid"
        if mode in {"mineru", "docling"}:
            options = dict(docling_options or {}) if mode == "docling" else {}
            result = create_extractor(
                mode,
                processed_root=self.processed_root,
                page_range=page_range,
                **options,
            ).extract(pdf_path)
            result.setdefault("metadata", {}).update({
                "requested_mode": requested_mode,
                "actual_mode": mode,
                "router_version": self.ROUTER_VERSION,
            })
            result["extractor_provenance"] = {"mode": mode, "sources": [mode]}
            return result
        if mode != "hybrid":
            raise ValueError("Extraction mode must be mineru, docling, or hybrid")

        mineru = create_extractor(
            "mineru", processed_root=self.processed_root, page_range=page_range
        ).extract(pdf_path)
        docling = create_extractor(
            "docling", page_range=page_range, **(docling_options or {})
        ).extract(pdf_path)
        blocks, reconciliation = self._deduplicate_blocks(
            mineru["blocks"] + docling["blocks"], return_reconciliation=True
        )
        result = {
            "schema_version": "1",
            "document": mineru["document"],
            "source_file": mineru["source_file"],
            "extractor": "hybrid",
            "metadata": {
                "candidates": ["mineru", "docling"],
                "requested_mode": requested_mode,
                "deduplicated": True,
                "input_block_count": len(mineru["blocks"]) + len(docling["blocks"]),
                "output_block_count": len(blocks),
                "reconciliation": reconciliation,
                "router_version": self.ROUTER_VERSION,
            },
            "blocks": blocks,
            "candidates": {"mineru": mineru, "docling": docling},
        }
        evidence = reconcile_with_pdf(result, pdf_path)
        resolution = self._resolve_conflicts_using_pdf(result["blocks"])
        result["metadata"]["pdf_evidence"] = evidence
        result["metadata"]["reconciliation"].update(resolution)
        result["extractor_provenance"] = {
            "mode": "hybrid",
            "sources": ["mineru", "docling"],
            "pdf_evidence": evidence.get("status"),
        }
        result["blocks"] = sorted(blocks, key=lambda item: (
            int(item.get("page", 1)), int(item.get("reading_order", 0)),
            int(item.get("block_index", 0))))
        result["pages"] = to_pages(result)
        return result

    @staticmethod
    def _resolve_conflicts_using_pdf(blocks):
        """Use page text evidence to label conflicts without deleting uncertainty.

        A conflict is safely resolved only when exactly one candidate is present
        in the PDF text layer.  If both, neither, or only visual evidence is
        available, every candidate remains in the output and is marked
        unresolved for downstream audit/indexing.
        """
        groups = {}
        for item in blocks:
            group = item.get("conflict_group")
            if group:
                groups.setdefault(group, []).append(item)
        resolved = unresolved = 0
        for group, items in groups.items():
            present = [item for item in items if item.get("pdf_validation") == "text_present"]
            if len(present) == 1:
                resolved += 1
                for item in items:
                    item["conflict_resolution"] = "resolved_by_pdf_text"
                    item["conflict_selected"] = item is present[0]
                    item["uncertain"] = False
            else:
                unresolved += 1
                for item in items:
                    item["conflict_resolution"] = "uncertain_preserved"
                    item["conflict_selected"] = True
                    item["uncertain"] = True
        return {"resolved_conflict_count": resolved,
                "unresolved_conflict_count": unresolved}

    @staticmethod
    def _deduplicate_blocks(blocks, *, return_reconciliation=False):
        """Deduplicate exact evidence and preserve near-match conflicts."""

        unique = {}
        result = []
        conflicts = []
        for item in blocks:
            candidate = deepcopy(item)
            key = (
                candidate.get("type", "unknown"),
                int(candidate.get("page", 1)),
                " ".join(str(candidate.get("content", "")).split()).lower(),
                str(candidate.get("bbox", "")),
            )
            existing = unique.get(key)
            if existing is None:
                candidate["provenance_sources"] = [candidate.get("provenance")]
                unique[key] = candidate
                result.append(candidate)
                continue
            source = candidate.get("provenance")
            if source and source not in existing["provenance_sources"]:
                existing["provenance_sources"].append(source)
            existing["duplicate_count"] = existing.get("duplicate_count", 1) + 1
        # A near match on the same PDF page is not silently discarded: it can
        # be MinerU's OCR spelling versus Docling's text-layer spelling.
        by_location = {}
        for item in result:
            location = (item.get("type", "unknown"), int(item.get("page", 1)))
            text = " ".join(str(item.get("content", "")).split()).casefold()
            if not text:
                continue
            for other in by_location.get(location, []):
                # Blocks emitted by the same extractor are separate source
                # items, not reconciliation candidates.  Comparing them
                # creates false conflicts for adjacent equations such as
                # two different sums on the same page.
                if other.get("provenance") == item.get("provenance"):
                    continue
                other_text = " ".join(str(other.get("content", "")).split()).casefold()
                ratio = SequenceMatcher(None, text, other_text).ratio()
                if 0.55 <= ratio < 1.0:
                    conflict_id = f"p{location[1]}-{len(conflicts) + 1}"
                    other["conflict_group"] = conflict_id
                    item["conflict_group"] = conflict_id
                    other["conflict"] = True
                    item["conflict"] = True
                    conflicts.append({"id": conflict_id, "page": location[1],
                                      "type": location[0], "similarity": round(ratio, 4),
                                      "sources": [other.get("provenance"), item.get("provenance")]})
            by_location.setdefault(location, []).append(item)
        reconciliation = {"conflicts": conflicts, "conflict_count": len(conflicts)}
        return (result, reconciliation) if return_reconciliation else result
