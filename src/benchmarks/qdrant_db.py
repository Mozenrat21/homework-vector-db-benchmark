import os
from pathlib import Path
from typing import List, Tuple
from uuid import uuid4

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, HnswConfigDiff, PointStruct, SearchParams, VectorParams

from .base import VectorDB


class QdrantDB(VectorDB):
    """Адаптер для benchmark-пошуку через Qdrant."""

    def __init__(
        self,
        collection_name: str = "benchmark_collection",
        host: str = os.getenv("QDRANT_HOST", "localhost"),
        port: int = int(os.getenv("QDRANT_PORT", "6333")),
        m: int = 32,
        ef_construct: int = 200,
        ef_search: int = 64,
        qdrant_storage_path: str = "data/qdrant_storage",
        timeout: int = 300,
        batch_size: int = 128,
        cleanup_artifacts: bool = False,
    ) -> None:
        """
        Ініціалізувати клієнт Qdrant і параметри колекції.

        Args:
            collection_name: Назва collection у Qdrant.
            host: Хост Qdrant.
            port: REST-порт Qdrant.
            m: HNSW M parameter.
            ef_construct: HNSW ef_construct parameter.
            qdrant_storage_path: Локальний шлях для оцінки disk size.
            timeout: Таймаут HTTP-запитів до Qdrant у секундах.
            batch_size: Розмір батча для upsert.
        """
        self.collection_name = collection_name
        self.client = QdrantClient(host=host, port=port, timeout=timeout)
        self.m = m
        self.ef_construct = ef_construct
        self.ef_search = ef_search
        self.qdrant_storage_path = Path(qdrant_storage_path)
        self.active_collection_name = collection_name
        self.batch_size = batch_size
        self.cleanup_artifacts = cleanup_artifacts

    def index(self, vectors: np.ndarray, ids: List[str]) -> None:
        """
        Створити collection і завантажити вектори в Qdrant.

        Очікується, що vectors вже float32 і L2-нормалізовані.
        """
        if vectors.ndim != 2:
            raise ValueError("vectors має бути масивом форми (N, dim)")

        if len(vectors) != len(ids):
            raise ValueError("Кількість векторів і IDs повинна збігатися")

        dim = vectors.shape[1]

        # На Windows bind mounts delete_collection може падати через permission issues
        # усередині Docker volume cleanup. Тому створюємо унікальну collection на запуск.
        self.active_collection_name = f"{self.collection_name}_{uuid4().hex[:8]}"

        self.client.create_collection(
            collection_name=self.active_collection_name,
            vectors_config=VectorParams(
                size=dim,
                distance=Distance.COSINE,
            ),
            hnsw_config=HnswConfigDiff(
                m=self.m,
                ef_construct=self.ef_construct,
            ),
        )

        for start in range(0, len(ids), self.batch_size):
            end = start + self.batch_size
            batch_ids = ids[start:end]
            batch_vectors = vectors[start:end]

            points = [
                PointStruct(
                    id=start + offset,
                    vector=vector.tolist(),
                    payload={"doc_id": str(doc_id)},
                )
                for offset, (doc_id, vector) in enumerate(zip(batch_ids, batch_vectors))
            ]

            self.client.upsert(
                collection_name=self.active_collection_name,
                points=points,
                wait=True,
            )

    def search(self, query_vec: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        """Виконати пошук top-k у Qdrant."""
        if query_vec.ndim != 1:
            raise ValueError("query_vec має бути вектором форми (dim,)")

        response = self.client.query_points(
            collection_name=self.active_collection_name,
            query=query_vec.astype(np.float32).tolist(),
            search_params=SearchParams(hnsw_ef=self.ef_search, exact=False),
            limit=top_k,
            with_payload=True,
        )

        return [
            (str(point.payload["doc_id"]), float(point.score))
            for point in response.points
        ]

    def disk_size_mb(self) -> float:
        """
        Оцінити розмір активної collection Qdrant на диску.
        """
        collection_path = self.qdrant_storage_path / "collections" / self.active_collection_name

        if not collection_path.exists():
            return 0.0

        total_bytes = 0
        for path in collection_path.rglob("*"):
            if path.is_file():
                total_bytes += path.stat().st_size

        return total_bytes / (1024 * 1024)

    def cleanup(self) -> None:
        """Закрити клієнт Qdrant."""
        if self.cleanup_artifacts:
            try:
                self.client.delete_collection(self.active_collection_name)
            except Exception:
                pass
        self.client.close()
