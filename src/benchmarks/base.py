from abc import ABC, abstractmethod
from typing import List, Tuple

import numpy as np


class VectorDB(ABC):
    """Спільний інтерфейс для всіх векторних бекендів у бенчмарку."""

    @abstractmethod
    def index(self, vectors: np.ndarray, ids: List[str]) -> None:
        """
        Побудувати індекс з масиву векторів.

        Args:
            vectors: Масив форми (N, dim) типу float32.
            ids: Список ID документів, паралельний до vectors.
        """
        raise NotImplementedError

    @abstractmethod
    def search(self, query_vec: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Знайти top-k найближчих документів для одного query-вектора.

        Args:
            query_vec: Вектор форми (dim,). Якщо треба, реалізація сама робить reshape.
            top_k: Скільки результатів повернути.

        Returns:
            Список пар (doc_id, score).
        """
        raise NotImplementedError

    @abstractmethod
    def disk_size_mb(self) -> float:
        """
        Повернути розмір індексу на диску в мегабайтах.

        Для повністю in-memory реалізацій можна повертати 0.0,
        якщо індекс не зберігається у файл.
        """
        raise NotImplementedError

    def cleanup(self) -> None:
        """Звільнити ресурси, якщо це потрібно конкретній реалізації."""
        pass
