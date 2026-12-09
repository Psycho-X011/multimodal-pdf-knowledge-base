"""Optional, local-only cross-encoder reranking."""

from __future__ import annotations

import math
from contextlib import suppress
from typing import Any, Iterable


DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"


def _mps_available() -> bool:
    """Return runtime MPS capability without making torch mandatory."""
    try:
        import torch

        return bool(torch.backends.mps.is_available())
    except (ImportError, AttributeError, RuntimeError):
        return False


def _runtime_device(requested: str) -> str:
    return "cpu" if requested == "mps" and not _mps_available() else requested


class LocalReranker:
    """Lazy CrossEncoder wrapper with an honest, order-preserving fallback.

    Loading is local-only unless ``allow_download=True`` is explicitly set.
    Constructing this class never loads a model or allocates accelerator
    memory.
    """

    def __init__(self, model: Any | None = None):
        self.model = model
        self._injected = model is not None
        self._attempted = False
        self.unavailable_reason: str | None = None
        self.configure()

    def configure(
        self,
        *,
        enabled: bool = False,
        model_name: str = DEFAULT_MODEL,
        batch_size: int = 8,
        candidate_pool: int = 30,
        device: str = "cpu",
        allow_download: bool = False,
    ) -> "LocalReranker":
        if batch_size < 1 or candidate_pool < 1:
            raise ValueError("Batch size and candidate pool must be positive.")
        if device not in ("cpu", "mps"):
            raise ValueError("Device must be cpu or mps.")
        self.enabled = enabled
        self.model_name = model_name
        self.batch_size = batch_size
        self.candidate_pool = candidate_pool
        self.requested_device = device
        self.device = _runtime_device(device)
        self.allow_download = allow_download
        if not self._injected:
            self.model = None
        self._attempted = False
        self.unavailable_reason = None
        return self

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def _load(self) -> bool:
        if self.model is not None:
            return True
        if not self.enabled:
            self.unavailable_reason = "disabled"
            return False
        if self._attempted:
            return False
        self._attempted = True
        try:
            from sentence_transformers import CrossEncoder

            kwargs = {"device": self.device, "local_files_only": not self.allow_download}
            # A local snapshot is an explicit, offline model source.  The
            # model id remains supported for an explicitly authorized cache
            # lookup/download, but this wrapper never substitutes keywords.
            self.model = CrossEncoder(self.model_name, **kwargs)
            return True
        except Exception as exc:
            # MPS can be available but fail for a model/operator; retry on CPU.
            if self.device == "mps":
                try:
                    self.device = "cpu"
                    self.model = CrossEncoder(
                        self.model_name,
                        device="cpu",
                        local_files_only=not self.allow_download,
                    )
                    return True
                except Exception as cpu_exc:
                    self.unavailable_reason = (
                        f"load_failed:mps={type(exc).__name__},cpu={type(cpu_exc).__name__}"
                    )
                    return False
            self.unavailable_reason = f"load_failed:{type(exc).__name__}"
            return False

    def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        predict_kwargs = {
            "batch_size": self.batch_size,
            "show_progress_bar": False,
            "convert_to_numpy": True,
        }
        # Injected test/dummy models need not have torch importable.  The
        # real CrossEncoder path gets the identity activation when torch is
        # available, preserving raw logits.
        try:
            import torch
        except ImportError:
            torch = None
        if torch is not None:
            predict_kwargs["activation_fn"] = torch.nn.Identity()
        scores = self.model.predict(pairs, **predict_kwargs)
        values = [float(value) for value in scores]
        if len(values) != len(pairs) or not all(math.isfinite(value) for value in values):
            raise ValueError("Cross encoder must return one finite logit per pair.")
        return values

    def score(self, query: str, content: str, content_type: str = "text") -> float | None:
        """Return one raw logit, or ``None`` when the model is unavailable."""
        del content_type  # retained for compatibility with existing callers
        if not self._load():
            return None
        try:
            return self._predict([(query, content)])[0]
        except Exception as exc:
            self.unavailable_reason = f"inference_failed:{type(exc).__name__}"
            return None

    def rerank(
        self, query: str, candidates: Iterable[dict[str, Any]], final_k: int = 8
    ) -> list[dict[str, Any]]:
        if final_k < 0:
            raise ValueError("final_k must be nonnegative.")
        items = [dict(candidate) for candidate in candidates]
        if not items or final_k == 0:
            return []
        pool = items[: self.candidate_pool]
        if self._load():
            try:
                scores = self._predict(
                    [(query, str(item.get("content", ""))) for item in pool]
                )
                for item, score in zip(pool, scores):
                    item.update(
                        rerank_score=score,
                        rerank_status="available",
                        rerank_model=self.model_name,
                        rerank_score_type="logit",
                    )
                self.unavailable_reason = None
                return sorted(pool, key=lambda item: item["rerank_score"], reverse=True)[
                    :final_k
                ]
            except Exception as exc:
                self.unavailable_reason = f"inference_failed:{type(exc).__name__}"
        for item in items:
            item.update(
                rerank_score=None,
                rerank_status="unavailable",
                rerank_reason=self.unavailable_reason,
            )
        return items[:final_k]

    def close(self) -> None:
        """Release model references and accelerator memory, if any."""
        model = self.model
        self.model = None
        if model is not None:
            with suppress(Exception):
                del model
        if self.device == "mps":
            with suppress(Exception):
                import torch

                torch.mps.empty_cache()

    def __enter__(self) -> "LocalReranker":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()
