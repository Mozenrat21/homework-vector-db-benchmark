from pathlib import Path
import shutil
from typing import List, Tuple

import chromadb
import numpy as np
from chromadb.config import Settings

from .base import VectorDB


class ChromaDB(VectorDB):
    """Адаптер для benchmark-пошуку через локальний persistent Chroma."""

    def __init__(
        self,
        collection_name: str = "benchmark_collection",
        persist_path: str = "data/chroma",
        m: int = 16,
        ef_construction: int = 100,
        ef_search: int = 32,
        cleanup_artifacts: bool = False,
    ) -> None:
        """
        Підготувати persistent Chroma-клієнт.

        Args:
            collection_name: Назва колекції.
            persist_path: Локальна директорія для збереження Chroma-даних.
        """
        self.collection_name = collection_name
        self.persist_path = Path(persist_path)
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.cleanup_artifacts = cleanup_artifacts

        if self.persist_path.exists():
            shutil.rmtree(self.persist_path)
        self.persist_path.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(self.persist_path),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = None

    def index(self, vectors: np.ndarray, ids: List[str]) -> None:
        """
        Створити або перевизначити колекцію та завантажити вектори.

        Очікується, що vectors вже float32 і L2-нормалізовані.
        """
        if vectors.ndim != 2:
            raise ValueError("vectors має бути масивом форми (N, dim)")

        if len(vectors) != len(ids):
            raise ValueError("Кількість векторів і IDs повинна збігатися")

        existing_collections = self.client.list_collections()
        existing_names = {collection.name for collection in existing_collections}
        if self.collection_name in existing_names:
            self.client.delete_collection(self.collection_name)

        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "hnsw:M": self.m,
                "hnsw:construction_ef": self.ef_construction,
                "hnsw:search_ef": self.ef_search,
            },
        )

        batch_size = 1000
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            batch_ids = ids[start:end]
            batch_vectors = vectors[start:end]

            self.collection.add(
                ids=batch_ids,
                embeddings=batch_vectors.tolist(),
            )

    def search(self, query_vec: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        """Виконати пошук top-k у Chroma."""
        if self.collection is None:
            raise RuntimeError("Індекс ще не побудований. Спочатку виклич index().")

        if query_vec.ndim != 1:
            raise ValueError("query_vec має бути вектором форми (dim,)")

        results = self.collection.query(
            query_embeddings=[query_vec.astype(np.float32).tolist()],
            n_results=top_k,
        )

        ids = results["ids"][0]
        distances = results["distances"][0]

        scored_results: List[Tuple[str, float]] = []
        for doc_id, distance in zip(ids, distances):
            score = 1.0 - float(distance)
            scored_results.append((str(doc_id), score))

        return scored_results

    def disk_size_mb(self) -> float:
        """Повернути сумарний розмір Chroma-даних на диску в MB."""
        if not self.persist_path.exists():
            return 0.0

        total_bytes = 0
        for path in self.persist_path.rglob("*"):
            if path.is_file():
                total_bytes += path.stat().st_size

        return total_bytes / (1024 * 1024)

    def cleanup(self) -> None:
        """Скинути посилання на активну колекцію."""
        self.collection = None
        self.client = None
        if self.cleanup_artifacts and self.persist_path.exists():
            try:
                shutil.rmtree(self.persist_path)
            except OSError:
                pass
