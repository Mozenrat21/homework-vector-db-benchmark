from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np

from .base import VectorDB


class FaissFlatDB(VectorDB):
    """Точний baseline на FAISS Flat з cosine similarity через inner product."""

    def __init__(
        self,
        index_path: str = "data/indexes/faiss_flat.index",
        cleanup_artifacts: bool = False,
    ) -> None:
        """Підготувати шляхи та службові поля для FAISS Flat."""
        self.index_path = Path(index_path)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.cleanup_artifacts = cleanup_artifacts

        self.faiss_index: faiss.Index | None = None
        self.ids: List[str] = []

    def index(self, vectors: np.ndarray, ids: List[str]) -> None:
        """
        Побудувати точний FAISS Flat-індекс.

        Очікується, що вектори вже мають тип float32 і L2-нормалізовані.
        """
        if vectors.ndim != 2:
            raise ValueError("vectors має бути масивом форми (N, dim)")

        if len(vectors) != len(ids):
            raise ValueError("Кількість векторів і IDs повинна збігатися")

        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)

        self.faiss_index = index
        self.ids = list(ids)

        if self.index_path.exists():
            try:
                self.index_path.unlink()
            except OSError:
                pass
        faiss.write_index(index, str(self.index_path))

    def search(self, query_vec: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Виконати точний пошук top-k сусідів для одного query-вектора.
        """
        if self.faiss_index is None:
            raise RuntimeError("Індекс ще не побудований. Спочатку виклич index().")

        if query_vec.ndim != 1:
            raise ValueError("query_vec має бути вектором форми (dim,)")

        query = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        scores, indices = self.faiss_index.search(query, top_k)

        results: List[Tuple[str, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx == -1:
                continue
            results.append((self.ids[idx], float(score)))

        return results

    def disk_size_mb(self) -> float:
        """Повернути розмір збереженого індексу на диску в MB."""
        if not self.index_path.exists():
            return 0.0
        return self.index_path.stat().st_size / (1024 * 1024)

    def cleanup(self) -> None:
        """Очистити посилання на індекс у пам'яті."""
        self.faiss_index = None
        if self.cleanup_artifacts and self.index_path.exists():
            try:
                self.index_path.unlink()
            except OSError:
                pass
