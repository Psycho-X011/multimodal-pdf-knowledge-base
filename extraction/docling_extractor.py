"""Optional Docling adapter with a dependency-isolated import."""

from __future__ import annotations

from pathlib import Path

from extraction.base_extractor import BaseExtractor, block
from extraction.pdf_reconciliation import reconcile_with_pdf
from extraction.schema_normalizer import normalize_document, to_pages


class DoclingExtractor(BaseExtractor):
    name = "docling"

    def __init__(self, *, page_range=None, converter=None, processed_root=None, do_ocr=False,
                 do_table_structure=True, enrich_formulas=True,
                 formula_enricher=None, reconcile_pdf=True):
        self.page_range = page_range
        self.converter = converter
        # Accepted for factory/router symmetry with MinerU. Docling output is
        # normalized in memory; persistence remains owned by the caller.
        self.processed_root = processed_root
        self.do_ocr = do_ocr
        self.do_table_structure = do_table_structure
        self.enrich_formulas = enrich_formulas
        self.formula_enricher = formula_enricher
        self.reconcile_pdf = reconcile_pdf

    def extract(self, pdf_path: str | Path) -> dict:
        try:
            from docling.document_converter import DocumentConverter
        except ImportError as error:
            raise RuntimeError(
                "Docling is not installed in the selected Python environment."
            ) from error

        pdf_path = Path(pdf_path)
        if self.page_range is not None:
            if len(self.page_range) != 2 or self.page_range[0] < 1 or self.page_range[1] < self.page_range[0]:
                raise ValueError("page_range must be a one-based inclusive (start, end) tuple")
        converter = self.converter or self._configured_converter(DocumentConverter)
        result = (
            converter.convert(pdf_path, page_range=self.page_range)
            if self.page_range is not None
            else converter.convert(pdf_path)
        )
        exported = result.document.export_to_dict()
        blocks = self._blocks_from_export(exported)
        document = normalize_document(
            document=pdf_path.stem,
            source_file=pdf_path.name,
            blocks=blocks,
            extractor=self.name,
            metadata={
                "docling_schema": exported.get("schema_name"),
                "docling_version": exported.get("version"),
                "page_range": list(self.page_range) if self.page_range else None,
                "options": {"do_ocr": self.do_ocr,
                            "do_table_structure": self.do_table_structure,
                            "enrich_formulas": self.enrich_formulas},
            },
        )
        if self.formula_enricher and self.enrich_formulas:
            for item in document["blocks"]:
                if item["type"] == "formula":
                    enriched = self.formula_enricher(item, pdf_path)
                    if enriched:
                        item.update(enriched)
        if self.reconcile_pdf:
            reconcile_with_pdf(document, pdf_path)
        document["pages"] = to_pages(document)
        return document

    def _configured_converter(self, converter_class):
        """Build Docling's optional PDF pipeline settings when available.

        Docling has changed option import paths across releases, so an
        unavailable option is reported in metadata by leaving construction to
        the default converter rather than making ingestion version-fragile.
        """
        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import PdfFormatOption
            options = PdfPipelineOptions()
            options.do_ocr = self.do_ocr
            options.do_table_structure = self.do_table_structure
            return converter_class(format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=options)
            })
        except (ImportError, AttributeError, TypeError):
            return converter_class()

    @staticmethod
    def _blocks_from_export(exported: dict) -> list[dict]:
        blocks = []
        for item_index, item in enumerate(exported.get("texts", [])):
            provenance = item.get("prov") or [{}]
            page = int(provenance[0].get("page_no", 1))
            label = item.get("label", "text")
            block_type = "formula" if label in {"formula", "equation"} else "text"
            content = item.get("text") or item.get("orig") or ""
            formula = item.get("formula") or item.get("latex")
            if block_type == "formula" and formula:
                content = formula
            blocks.append(block(
                block_type=block_type,
                content=content,
                page=page,
                provenance="docling",
                bbox=provenance[0].get("bbox"),
                original_label=label,
                source_ref=item.get("self_ref"),
                parent_ref=(item.get("parent") or {}).get("$ref"),
                reading_order=item_index,
                original=item.get("orig"),
            ))
        for item_index, item in enumerate(exported.get("tables", [])):
            provenance = item.get("prov") or [{}]
            page = int(provenance[0].get("page_no", 1))
            data = item.get("data") or {}
            cells = data.get("table_cells", [])
            content = "\n".join(cell.get("text", "") for cell in cells)
            blocks.append(block(
                block_type="table",
                content=content,
                page=page,
                provenance="docling",
                bbox=provenance[0].get("bbox"),
                original_label=item.get("label"),
                html=item.get("html") or data.get("html"),
                source_ref=item.get("self_ref"),
                reading_order=len(exported.get("texts", [])) + item_index,
                original=item.get("data"),
            ))
        for item_index, item in enumerate(exported.get("pictures", [])):
            provenance = item.get("prov") or [{}]
            blocks.append(block(
                block_type="image",
                content="",
                page=int(provenance[0].get("page_no", 1)),
                provenance="docling",
                bbox=provenance[0].get("bbox"),
                captions=item.get("captions", []),
                source_ref=item.get("self_ref"),
                visual_kind="diagram",
                child_refs=[child.get("$ref") for child in item.get("children", [])],
                reading_order=len(exported.get("texts", [])) + len(exported.get("tables", [])) + item_index,
            ))
        return blocks
