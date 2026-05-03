import os
from typing import List, Tuple

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

from .base import VectorDB


class PgVectorDB(VectorDB):
    """Адаптер для benchmark-пошуку через Postgres + pgvector."""

    def __init__(
        self,
        host: str = os.getenv("PGVECTOR_HOST", "localhost"),
        port: int = int(os.getenv("PGVECTOR_PORT", "5432")),
        dbname: str = os.getenv("POSTGRES_DB", "bench"),
        user: str = os.getenv("POSTGRES_USER", "bench"),
        password: str = os.getenv("POSTGRES_PASSWORD", "bench"),
        table_name: str = "documents",
        index_name: str = "documents_embedding_hnsw_idx",
        m: int = 16,
        ef_construction: int = 64,
        ef_search: int = 64,
        batch_size: int = 5000,
        maintenance_work_mem: str = "512MB",
        cleanup_artifacts: bool = False,
    ) -> None:
        """
        Підготувати з'єднання з Postgres і параметри HNSW-індексу.

        m=16, ef_construction=64 — нормальний навчальний/локальний профіль.
        m=32, ef_construction=200 — важкий профіль, може будуватись багато годин.
        """
        self.table_name = table_name
        self.index_name = index_name
        self.m = int(m)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.batch_size = int(batch_size)
        self.maintenance_work_mem = maintenance_work_mem
        self.cleanup_artifacts = cleanup_artifacts
        self.dim: int | None = None

        self.conn = psycopg.connect(
            host=host,
            port=port,
            dbname=dbname,
            user=user,
            password=password,
            autocommit=True,
        )

        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)

        self.conn.execute(f"SET hnsw.ef_search = {self.ef_search}")

    def index(self, vectors: np.ndarray, ids: List[str]) -> None:
        """
        Створити таблицю, завантажити вектори і побудувати HNSW-індекс.

        Важливо:
        - вставка даних комітиться ДО створення індексу;
        - якщо CREATE INDEX скасувати, таблиця з даними не зникає;
        - HNSW-параметри зроблені адекватними для локального запуску.
        """
        if vectors.ndim != 2:
            raise ValueError("vectors має бути масивом форми (N, dim)")

        if len(vectors) != len(ids):
            raise ValueError("Кількість векторів і IDs повинна збігатися")

        self.dim = int(vectors.shape[1])
        total = len(ids)

        print(
            f"[pgvector] start index: rows={total}, dim={self.dim}, "
            f"m={self.m}, ef_construction={self.ef_construction}, "
            f"ef_search={self.ef_search}"
        )

        drop_index_query = sql.SQL("DROP INDEX IF EXISTS {index_name}").format(
            index_name=sql.Identifier(self.index_name)
        )

        drop_table_query = sql.SQL("DROP TABLE IF EXISTS {table_name}").format(
            table_name=sql.Identifier(self.table_name)
        )

        create_table_query = sql.SQL(
            """
            CREATE TABLE {table_name} (
                doc_id TEXT PRIMARY KEY,
                embedding vector({dim})
            )
            """
        ).format(
            table_name=sql.Identifier(self.table_name),
            dim=sql.SQL(str(self.dim)),
        )

        insert_query = sql.SQL(
            "INSERT INTO {table_name} (doc_id, embedding) VALUES (%s, %s)"
        ).format(table_name=sql.Identifier(self.table_name))

        create_index_query = sql.SQL(
            """
            CREATE INDEX {index_name}
            ON {table_name}
            USING hnsw (embedding vector_cosine_ops)
            WITH (m = {m}, ef_construction = {ef_construction})
            """
        ).format(
            index_name=sql.Identifier(self.index_name),
            table_name=sql.Identifier(self.table_name),
            m=sql.SQL(str(self.m)),
            ef_construction=sql.SQL(str(self.ef_construction)),
        )

        analyze_query = sql.SQL("ANALYZE {table_name}").format(
            table_name=sql.Identifier(self.table_name)
        )

        # 1. Чистимо старий стан окремо.
        print("[pgvector] drop old index/table...")
        self.conn.execute(drop_index_query)
        self.conn.execute(drop_table_query)

        # 2. Створюємо таблицю окремо.
        print("[pgvector] create table...")
        self.conn.execute(create_table_query)

        # 3. Вставляємо дані в окремій транзакції.
        # Якщо CREATE INDEX потім скасується — ці дані вже будуть збережені.
        print(f"[pgvector] insert vectors in batches: batch_size={self.batch_size}")

        with self.conn.transaction():
            with self.conn.cursor() as cursor:
                for start in range(0, total, self.batch_size):
                    end = min(start + self.batch_size, total)

                    batch_rows = [
                        (doc_id, vector.astype(np.float32))
                        for doc_id, vector in zip(ids[start:end], vectors[start:end])
                    ]

                    cursor.executemany(insert_query, batch_rows)

                    if end % (self.batch_size * 10) == 0 or end == total:
                        print(f"[pgvector] inserted {end}/{total}")

        # 4. Підказуємо Postgres дати більше пам'яті на CREATE INDEX.
        print(f"[pgvector] set maintenance_work_mem={self.maintenance_work_mem}")
        self.conn.execute(f"SET maintenance_work_mem = '{self.maintenance_work_mem}'")

        # 5. Створюємо HNSW-індекс окремо.
        # Якщо цей крок скасувати — таблиця з даними лишиться.
        print("[pgvector] create HNSW index...")
        self.conn.execute(create_index_query)

        print("[pgvector] analyze table...")
        self.conn.execute(analyze_query)

        print("[pgvector] index ready")

    def search(self, query_vec: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        """Виконати пошук top-k у pgvector."""
        if query_vec.ndim != 1:
            raise ValueError("query_vec має бути вектором форми (dim,)")

        self.conn.execute(f"SET hnsw.ef_search = {self.ef_search}")

        query = np.asarray(query_vec, dtype=np.float32)

        search_query = sql.SQL(
            """
            SELECT
                doc_id,
                1 - (embedding <=> %s) AS score
            FROM {table_name}
            ORDER BY embedding <=> %s
            LIMIT %s
            """
        ).format(table_name=sql.Identifier(self.table_name))

        rows = self.conn.execute(search_query, (query, query, top_k)).fetchall()
        return [(str(doc_id), float(score)) for doc_id, score in rows]

    def disk_size_mb(self) -> float:
        """Повернути розмір HNSW-індексу на диску в MB."""
        size_query = "SELECT pg_relation_size(to_regclass(%s))"
        result = self.conn.execute(size_query, (self.index_name,)).fetchone()
        size_bytes = result[0] if result and result[0] is not None else 0
        return float(size_bytes) / (1024 * 1024)

    def cleanup(self) -> None:
        """Закрити з'єднання з Postgres."""
        if self.cleanup_artifacts and not self.conn.closed:
            try:
                drop_index_query = sql.SQL("DROP INDEX IF EXISTS {index_name}").format(
                    index_name=sql.Identifier(self.index_name)
                )
                drop_table_query = sql.SQL("DROP TABLE IF EXISTS {table_name}").format(
                    table_name=sql.Identifier(self.table_name)
                )
                self.conn.execute(drop_index_query)
                self.conn.execute(drop_table_query)
            except Exception:
                pass
        self.conn.close()
