"""MinerU CLI adapter; executes extraction instead of trusting stale outputs."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from extraction.base_extractor import BaseExtractor
from extraction.schema_normalizer import normalize_document


class MinerUExtractor(BaseExtractor):
    name = "mineru"

    def __init__(self, processed_root="data/staging_v23_extraction", *, output_dir=None,
                 runner=None, tier="standard", timeout=7200, page_range=None):
        self.processed_root = Path(processed_root)
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.runner = runner
        self.tier = tier
        self.timeout = timeout
        self.page_range = page_range

    def extract(self, pdf_path: str | Path) -> dict:
        pdf_path = Path(pdf_path).resolve()
        runner = self.runner
        if runner is None:
            from preprocessing.pdf_processor import PDFProcessor
            processor = PDFProcessor(raw_dir=pdf_path.parent,
                                     processed_dir=self.processed_root,
                                     tier=self.tier, timeout=self.timeout)
            runner = processor.extract_mineru

        source_pages = (
            list(range(self.page_range[0], self.page_range[1] + 1))
            if self.page_range else None
        )

        # The adapter is benchmark/integration scoped.  Persist only when the
        # caller explicitly supplies an output directory (normally staging).
        if self.output_dir is None:
            with TemporaryDirectory(prefix="mineru_adapter_result_") as temp_dir:
                # PDFProcessor.copytree creates the destination itself.
                output_dir = Path(temp_dir) / f"{Path(temp_dir).name}_output"
                output_dir.mkdir()
                if self.page_range is None:
                    runner(pdf_path, output_dir)
                else:
                    runner(pdf_path, output_dir, page_range=self.page_range)
                return self.from_structured(
                    output_dir / "structured_content.json",
                    pdf_path,
                    source_pages=source_pages,
                )

        output_dir = self.output_dir
        if self.page_range is None:
            runner(pdf_path, output_dir)
        else:
            runner(pdf_path, output_dir, page_range=self.page_range)
        return self.from_structured(output_dir / "structured_content.json", pdf_path,
                                    source_pages=source_pages)

    @classmethod
    def from_structured(cls, structured_path, pdf_path, *, page_offset=0, source_pages=None):
        """Explicit read-only import for an already extracted document."""
        pdf_path = Path(pdf_path)
        data = json.loads(Path(structured_path).read_text(encoding="utf-8"))
        items = []
        page_data_list = sorted(data.get("pages", []), key=lambda p: p.get("page_idx", 0))
        if source_pages is not None and len(source_pages) != len(page_data_list):
            raise ValueError("source_pages must contain one entry per MinerU page")
        for page_number, page_data in enumerate(page_data_list):
            for source in page_data.get("blocks", []):
                item = dict(source)
                item["page"] = (
                    int(source_pages[page_number])
                    if source_pages is not None
                    else int(page_data.get("page_idx", 0)) + 1 + page_offset
                )
                item.setdefault("provenance", cls.name)
                item.setdefault("extractor", cls.name)
                items.append(item)
        document = normalize_document(document=pdf_path.stem, source_file=pdf_path.name,
                                  blocks=items, extractor=cls.name,
                                  metadata=data.get("metadata", {}))
        # MinerU's structured output is authoritative for layout, while the
        # original PDF remains the evidence anchor for text/page claims.
        from extraction.pdf_reconciliation import reconcile_with_pdf
        reconcile_with_pdf(document, pdf_path)
        return document
