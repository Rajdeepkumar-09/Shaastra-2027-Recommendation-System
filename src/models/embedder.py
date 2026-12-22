"""Sentence-Transformers embedder with safe GPU->CPU resolution, FP16 CUDA & asymmetric prefixes."""

from __future__ import annotations

import threading
from functools import lru_cache
from typing import Protocol

import numpy as np

from src.config import resolve_device, settings

# Asymmetric query/passage instruction prefix registry (lower-cased substring match)
MODEL_PREFIXES: dict[str, tuple[str, str]] = {
    "bge-small-en": ("Represent this sentence for searching relevant passages: ", ""),
    "bge-base-en": ("Represent this sentence for searching relevant passages: ", ""),
    "bge-large-en": ("Represent this sentence for searching relevant passages: ", ""),
    "bge-m3": ("", ""),
    "e5-": ("query: ", "passage: "),
    "gte-large-en": ("", ""),
}


def get_model_prefixes(model_name: str) -> tuple[str, str]:
    """Return `(query_prefix, passage_prefix)` for a given HuggingFace model ID."""
    low = (model_name or "").lower()
    for key, pair in MODEL_PREFIXES.items():
        if key in low:
            return pair
    return ("", "")


class TextEmbedder(Protocol):
    """Protocol implemented by both SentenceTransformerEmbedder and test fakes."""

    @property
    def dimension(self) -> int: ...

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape `(len(texts), dimension)`."""
        ...


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D numpy array as float32."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr if norm == 0.0 else (arr / norm).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / norms).astype(np.float32)


class SentenceTransformerEmbedder:
    """Lazy-friendly wrapper around `sentence-transformers` honoring `resolve_device()`."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        *,
        use_fp16_on_cuda: bool = True,
        batch_size: int = 16,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name or settings.embedding_model
        self.device = resolve_device(device)
        self.batch_size = max(1, int(batch_size))
        self.query_prefix, self.passage_prefix = get_model_prefixes(self.model_name)

        kwargs: dict[str, object] = {"device": self.device}
        if "gte-" in self.model_name.lower() or "alibaba-nlp" in self.model_name.lower():
            kwargs["trust_remote_code"] = True
        if use_fp16_on_cuda and self.device.startswith("cuda"):
            import torch

            kwargs["model_kwargs"] = {"torch_dtype": torch.float16}

        self._model = SentenceTransformer(self.model_name, **kwargs)
        self._lock = threading.Lock()
        dim_fn = getattr(
            self._model,
            "get_embedding_dimension",
            getattr(self._model, "get_sentence_embedding_dimension", None),
        )
        if dim_fn is None:
            raise RuntimeError("Embedding model does not expose an embedding dimension method")
        self._dimension = int(dim_fn())

        @lru_cache(maxsize=512)
        def _encode_single_cached(text: str) -> tuple[float, ...]:
            with self._lock:
                vec = self._model.encode(
                    [text],
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                    batch_size=1,
                )[0]
            normed = l2_normalize(vec)
            return tuple(float(x) for x in normed)

        self._encode_single_cached = _encode_single_cached

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode raw texts without prefixes (preserves Part 1 `fast` behavior verbatim)."""
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        if len(texts) <= 8:
            rows = [
                np.asarray(self._encode_single_cached(t), dtype=np.float32)
                for t in texts
            ]
            return np.vstack(rows)
        with self._lock:
            vecs = self._model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
                batch_size=self.batch_size,
            )
        return l2_normalize(vecs)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        """Encode queries with the model-specific query instruction prefix."""
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        prefixed = [f"{self.query_prefix}{t}" if self.query_prefix else t for t in texts]
        return self.encode(prefixed)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        """Encode catalog passages/documents with the model-specific passage prefix."""
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        prefixed = [f"{self.passage_prefix}{t}" if self.passage_prefix else t for t in texts]
        return self.encode(prefixed)
