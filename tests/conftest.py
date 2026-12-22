"""Pytest bootstrap: load faiss before other native extensions on Windows."""

from __future__ import annotations

try:
    import faiss

    faiss.omp_set_num_threads(1)
except ImportError:
    pass
