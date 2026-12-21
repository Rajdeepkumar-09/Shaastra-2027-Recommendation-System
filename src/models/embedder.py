"""Sentence-Transformers embedder with safe GPU->CPU device resolution."""

from __future__ import annotations

import threading
from functools import lru_cache
from typing import Protocol

import numpy as np

from src.config import resolve_device, settings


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
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name or settings.embedding_model
        self.device = resolve_device(device)
        self._model = SentenceTransformer(self.model_name, device=self.device)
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
                )[0]
            normed = l2_normalize(vec)
            return tuple(float(x) for x in normed)

        self._encode_single_cached = _encode_single_cached

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(self, texts: list[str]) -> np.ndarray:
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
            )
        return l2_normalize(vecs)
