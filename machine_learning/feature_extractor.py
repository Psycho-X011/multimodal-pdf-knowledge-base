from __future__ import annotations

import re


class QueryFeatureExtractor:
    def transform_one(self, query: str) -> list[float]:
        text = query or ""
        return [
            float(len(text)),
            float(len(text.split())),
            float(bool(re.search(r"formula|equation|فرمول|معادله|[=^_]", text.casefold()))),
            float(bool(re.search(r"table|جدول", text.casefold()))),
            float(bool(re.search(r"chart|نمودار", text.casefold()))),
            float(bool(re.search(r"compare|مقایسه", text.casefold()))),
        ]

    def transform(self, queries):
        return [self.transform_one(query) for query in queries]
