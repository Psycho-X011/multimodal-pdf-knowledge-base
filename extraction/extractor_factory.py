"""Factory for configured extraction engines."""
from extraction.docling_extractor import DoclingExtractor
from extraction.mineru_extractor import MinerUExtractor


def create_extractor(name: str, **kwargs):
    normalized = name.lower().strip()
    if normalized == "mineru":
        return MinerUExtractor(**kwargs)
    if normalized == "docling":
        return DoclingExtractor(**kwargs)
    raise ValueError(f"Unsupported extractor: {name}")
