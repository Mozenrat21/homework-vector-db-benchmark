import argparse
import csv
import json
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Callable, Dict, List, TextIO

import numpy as np

from .benchmarks.chroma_db import ChromaDB
from .benchmarks.faiss_flat import FaissFlatDB
from .benchmarks.faiss_hnsw import FaissHNSWDB
from .benchmarks.pgvector_db import PgVectorDB
from .benchmarks.qdrant_db import QdrantDB
from .metrics import latency_percentiles, mrr_at_k, recall_at_k


WARMUP_QUERIES = 50
NUM_REPEATS = 3
TOP_K = 10


@dataclass(frozen=True)
class BenchmarkJob:
    """Опис одного прогону benchmark з конкретною конфігурацією."""

    backend: str
    run_name: str
    factory: Callable[[], object]
    hnsw_m: int | None = None
    hnsw_ef_construction: int | None = None
    hnsw_ef_search: int | None = None


def load_ids(path: Path) -> List[str]:
    """Зчитати список ID з JSON-файлу."""
    with path.open("r", encoding="utf-8") as f:
        return [str(item) for item in json.load(f)]


def load_qrels(path: Path) -> Dict[str, set[str]]:
    """Зчитати qrels.tsv у словник формату {query_id: {doc_id, ...}}."""
    qrels: Dict[str, set[str]] = {}

    with path.open("r", encoding="utf-8") as f:
        next(f)  # пропускаємо header
        for line in f:
            query_id, corpus_id, score = line.strip().split("\t")
            if int(score) <= 0:
                continue
            qrels.setdefault(str(query_id), set()).add(str(corpus_id))

    return qrels


def benchmark_db(
    db,
    doc_vectors: np.ndarray,
    doc_ids: List[str],
    query_vectors: np.ndarray,
    query_ids: List[str],
    qrels: Dict[str, set[str]],
    top_k: int = TOP_K,
) -> Dict[str, float]:
    """Прогнати повний benchmark для одного векторного бекенду."""
    t0 = time.perf_counter()
    db.index(doc_vectors, ids=doc_ids)
    index_time_sec = time.perf_counter() - t0

    warmup_count = min(WARMUP_QUERIES, len(query_vectors))
    for query_vec in query_vectors[:warmup_count]:
        db.search(query_vec, top_k=top_k)

    all_latencies: List[List[float]] = []
    recalls: List[float] = []
    mrrs: List[float] = []

    for repeat in range(NUM_REPEATS):
        latencies_ms: List[float] = []

        for query_vec, query_id in zip(query_vectors, query_ids):
            t0 = time.perf_counter()
            results = db.search(query_vec, top_k=top_k)
            latency_ms = (time.perf_counter() - t0) * 1000
            latencies_ms.append(latency_ms)

            if repeat == 0:
                retrieved_ids = [doc_id for doc_id, _score in results]
                relevant_ids = qrels.get(query_id, set())
                recalls.append(recall_at_k(retrieved_ids, relevant_ids, k=top_k))
                mrrs.append(mrr_at_k(retrieved_ids, relevant_ids, k=top_k))

        all_latencies.append(latencies_ms)

    median_latencies_ms = np.median(np.array(all_latencies, dtype=np.float32), axis=0)
    latency_stats = latency_percentiles(median_latencies_ms.tolist())

    return {
        "index_time_sec": round(float(index_time_sec), 2),
        "disk_mb": round(float(db.disk_size_mb()), 1),
        "latency_p50_ms": round(latency_stats["p50"], 3),
        "latency_p95_ms": round(latency_stats["p95"], 3),
        "latency_p99_ms": round(latency_stats["p99"], 3),
        "recall_at_10": round(float(np.mean(recalls)), 4),
        "mrr_at_10": round(float(np.mean(mrrs)), 4),
        "num_queries": len(query_vectors),
    }


def slugify(value: str) -> str:
    """Перетворити назву конфігурації на безпечний slug для файлів і таблиць."""
    slug = []
    for char in value.lower():
        if char.isalnum():
            slug.append(char)
        else:
            slug.append("_")
    collapsed = "".join(slug).strip("_")
    while "__" in collapsed:
        collapsed = collapsed.replace("__", "_")
    return collapsed or "benchmark"


def shorten_identifier(prefix: str, value: str, max_len: int = 63) -> str:
    """Побудувати короткий SQL-safe identifier."""
    identifier = f"{prefix}_{slugify(value)}"
    if len(identifier) <= max_len:
        return identifier
    return identifier[:max_len].rstrip("_")


def hnsw_run_name(backend: str, m: int, ef_construction: int, ef_search: int) -> str:
    """Побудувати читабельну назву одного HNSW-прогону."""
    return f"{backend}_m{m}_efc{ef_construction}_efs{ef_search}"


def build_jobs(args: argparse.Namespace, session_id: str) -> List[BenchmarkJob]:
    """Побудувати список конкретних benchmark jobs відповідно до sweep-параметрів."""
    artifacts_dir = Path(args.artifacts_dir) / session_id
    jobs: List[BenchmarkJob] = []

    if "faiss_flat" in args.backends:
        run_name = "faiss_flat"
        index_path = artifacts_dir / "faiss_flat" / "faiss_flat.index"
        jobs.append(
            BenchmarkJob(
                backend="faiss_flat",
                run_name=run_name,
                factory=lambda index_path=str(index_path), keep_artifacts=args.keep_artifacts: FaissFlatDB(
                    index_path=index_path,
                    cleanup_artifacts=not keep_artifacts,
                ),
            )
        )

    if "faiss_hnsw" in args.backends:
        for m, ef_construction, ef_search in product(
            args.faiss_hnsw_m,
            args.faiss_hnsw_ef_construction,
            args.faiss_hnsw_ef_search,
        ):
            run_name = hnsw_run_name("faiss_hnsw", m, ef_construction, ef_search)
            index_path = artifacts_dir / "faiss_hnsw" / f"{run_name}.index"
            jobs.append(
                BenchmarkJob(
                    backend="faiss_hnsw",
                    run_name=run_name,
                    hnsw_m=m,
                    hnsw_ef_construction=ef_construction,
                    hnsw_ef_search=ef_search,
                    factory=lambda m=m, ef_construction=ef_construction, ef_search=ef_search, index_path=str(index_path), keep_artifacts=args.keep_artifacts: FaissHNSWDB(
                        index_path=index_path,
                        m=m,
                        ef_construction=ef_construction,
                        ef_search=ef_search,
                        cleanup_artifacts=not keep_artifacts,
                    ),
                )
            )

    if "qdrant" in args.backends:
        for m, ef_construction, ef_search in product(
            args.qdrant_m,
            args.qdrant_ef_construction,
            args.qdrant_ef_search,
        ):
            run_name = hnsw_run_name("qdrant", m, ef_construction, ef_search)
            jobs.append(
                BenchmarkJob(
                    backend="qdrant",
                    run_name=run_name,
                    hnsw_m=m,
                    hnsw_ef_construction=ef_construction,
                    hnsw_ef_search=ef_search,
                    factory=lambda m=m, ef_construction=ef_construction, ef_search=ef_search, run_name=run_name, keep_artifacts=args.keep_artifacts, session_id=session_id: QdrantDB(
                        collection_name=slugify(f"{run_name}_{session_id}"),
                        m=m,
                        ef_construct=ef_construction,
                        ef_search=ef_search,
                        cleanup_artifacts=not keep_artifacts,
                    ),
                )
            )

    if "chroma" in args.backends:
        for m, ef_construction, ef_search in product(
            args.chroma_m,
            args.chroma_ef_construction,
            args.chroma_ef_search,
        ):
            run_name = hnsw_run_name("chroma", m, ef_construction, ef_search)
            persist_path = artifacts_dir / "chroma" / slugify(run_name)
            jobs.append(
                BenchmarkJob(
                    backend="chroma",
                    run_name=run_name,
                    hnsw_m=m,
                    hnsw_ef_construction=ef_construction,
                    hnsw_ef_search=ef_search,
                    factory=lambda m=m, ef_construction=ef_construction, ef_search=ef_search, run_name=run_name, persist_path=str(persist_path), keep_artifacts=args.keep_artifacts: ChromaDB(
                        collection_name=slugify(run_name),
                        persist_path=persist_path,
                        m=m,
                        ef_construction=ef_construction,
                        ef_search=ef_search,
                        cleanup_artifacts=not keep_artifacts,
                    ),
                )
            )

    if "pgvector" in args.backends:
        for m, ef_construction, ef_search in product(
            args.pg_m,
            args.pg_ef_construction,
            args.pg_ef_search,
        ):
            run_name = hnsw_run_name("pgvector", m, ef_construction, ef_search)
            table_name = shorten_identifier("docs", f"{run_name}_{session_id}")
            index_name = shorten_identifier("idx", f"{run_name}_{session_id}")
            jobs.append(
                BenchmarkJob(
                    backend="pgvector",
                    run_name=run_name,
                    hnsw_m=m,
                    hnsw_ef_construction=ef_construction,
                    hnsw_ef_search=ef_search,
                    factory=lambda m=m, ef_construction=ef_construction, ef_search=ef_search, table_name=table_name, index_name=index_name, keep_artifacts=args.keep_artifacts: PgVectorDB(
                        table_name=table_name,
                        index_name=index_name,
                        m=m,
                        ef_construction=ef_construction,
                        ef_search=ef_search,
                        cleanup_artifacts=not keep_artifacts,
                    ),
                )
            )

    return jobs


def save_results(path: Path, rows: List[dict]) -> None:
    """Зберегти фінальні результати benchmark у CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "backend",
        "run_name",
        "hnsw_m",
        "hnsw_ef_construction",
        "hnsw_ef_search",
        "index_time_sec",
        "disk_mb",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "recall_at_10",
        "mrr_at_10",
        "num_queries",
    ]

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def create_logger(log_path: Path) -> tuple[Callable[[str], None], TextIO]:
    """Побудувати logger, який дублює повідомлення в консоль і текстовий лог."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")

    def log(message: str) -> None:
        print(message)
        log_file.write(message + "\n")
        log_file.flush()

    return log, log_file


def parse_args() -> argparse.Namespace:
    """Розібрати CLI-аргументи для запуску benchmark."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--doc-embeddings",
        default="data/corpus_embeddings.npy",
        help="Шлях до .npy з ембедингами документів",
    )
    parser.add_argument(
        "--doc-ids",
        default="data/corpus_embeddings.ids.json",
        help="Шлях до JSON з IDs документів",
    )
    parser.add_argument(
        "--query-embeddings",
        default="data/query_embeddings.npy",
        help="Шлях до .npy з ембедингами queries",
    )
    parser.add_argument(
        "--query-ids",
        default="data/query_embeddings.ids.json",
        help="Шлях до JSON з IDs queries",
    )
    parser.add_argument(
        "--qrels",
        default="data/qrels.tsv",
        help="Шлях до qrels.tsv",
    )
    parser.add_argument(
        "--output",
        default="results/results.csv",
        help="Куди зберегти CSV з результатами",
    )
    parser.add_argument(
        "--terminal-log",
        default="results/benchmark_terminal.txt",
        help="Куди зберегти текстовий лог фінального benchmark output",
    )
    parser.add_argument(
        "--artifacts-dir",
        default="data/benchmark_artifacts",
        help="Директорія для тимчасових локальних артефактів benchmark",
    )
    parser.add_argument(
        "--keep-artifacts",
        action="store_true",
        help="Не видаляти локальні індекси/таблиці після вимірювання",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Обмежити кількість документів для smoke/middle запуску",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=None,
        help="Обмежити кількість queries для швидшого пробного запуску",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["faiss_flat", "faiss_hnsw", "qdrant", "chroma", "pgvector"],
        help="Список бекендів для запуску",
    )

    parser.add_argument(
        "--faiss-hnsw-m",
        nargs="+",
        type=int,
        default=[32],
        help="Список HNSW m для sweep у FAISS HNSW",
    )
    parser.add_argument(
        "--faiss-hnsw-ef-construction",
        nargs="+",
        type=int,
        default=[200],
        help="Список HNSW ef_construction для sweep у FAISS HNSW",
    )
    parser.add_argument(
        "--faiss-hnsw-ef-search",
        nargs="+",
        type=int,
        default=[64],
        help="Список HNSW ef_search для sweep у FAISS HNSW",
    )

    parser.add_argument(
        "--qdrant-m",
        nargs="+",
        type=int,
        default=[32],
        help="Список HNSW m для sweep у Qdrant",
    )
    parser.add_argument(
        "--qdrant-ef-construction",
        nargs="+",
        type=int,
        default=[200],
        help="Список HNSW ef_construct для sweep у Qdrant",
    )
    parser.add_argument(
        "--qdrant-ef-search",
        nargs="+",
        type=int,
        default=[64],
        help="Список HNSW ef_search для sweep у Qdrant",
    )

    parser.add_argument(
        "--chroma-m",
        nargs="+",
        type=int,
        default=[16],
        help="Список HNSW M для sweep у Chroma",
    )
    parser.add_argument(
        "--chroma-ef-construction",
        nargs="+",
        type=int,
        default=[100],
        help="Список HNSW construction_ef для sweep у Chroma",
    )
    parser.add_argument(
        "--chroma-ef-search",
        nargs="+",
        type=int,
        default=[32],
        help="Список HNSW search_ef для sweep у Chroma",
    )

    # Параметри pgvector HNSW.
    # Важливо: великі sweep-и на повному датасеті можуть будуватись дуже довго.
    parser.add_argument(
        "--pg-m",
        nargs="+",
        type=int,
        default=[16],
        help="Список HNSW m для sweep у pgvector",
    )
    parser.add_argument(
        "--pg-ef-construction",
        nargs="+",
        type=int,
        default=[64],
        help="Список HNSW ef_construction для sweep у pgvector",
    )
    parser.add_argument(
        "--pg-ef-search",
        nargs="+",
        type=int,
        default=[64],
        help="Список HNSW ef_search для sweep у pgvector",
    )

    return parser.parse_args()


def main() -> None:
    """Запустити benchmark для обраних векторних бекендів."""
    args = parse_args()
    log, log_file = create_logger(Path(args.terminal_log))

    try:
        doc_vectors = np.load(args.doc_embeddings).astype(np.float32)
        query_vectors = np.load(args.query_embeddings).astype(np.float32)
        doc_ids = load_ids(Path(args.doc_ids))
        query_ids = load_ids(Path(args.query_ids))
        qrels = load_qrels(Path(args.qrels))

        if len(doc_vectors) != len(doc_ids):
            raise ValueError("Кількість doc_vectors і doc_ids повинна збігатися")

        if len(query_vectors) != len(query_ids):
            raise ValueError("Кількість query_vectors і query_ids повинна збігатися")

        # 1. Обмежуємо кількість документів для smoke/middle запуску.
        # Це потрібно, щоб не індексувати всі 523K документів під час тесту.
        if args.max_docs is not None:
            doc_vectors = doc_vectors[: args.max_docs]
            doc_ids = doc_ids[: args.max_docs]

        # 2. Після обрізання документів фільтруємо qrels.
        # Інакше частина qrels буде посилатися на doc_id, яких уже немає в sample.
        doc_id_set = set(doc_ids)

        qrels = {
            query_id: relevant_ids & doc_id_set
            for query_id, relevant_ids in qrels.items()
        }

        qrels = {
            query_id: relevant_ids
            for query_id, relevant_ids in qrels.items()
            if relevant_ids
        }

        # 3. Залишаємо тільки ті queries, для яких після фільтрації ще є relevant docs.
        filtered_pairs = [
            (query_vec, query_id)
            for query_vec, query_id in zip(query_vectors, query_ids)
            if query_id in qrels
        ]

        if not filtered_pairs:
            raise ValueError(
                "Не знайдено queries, які присутні у qrels після фільтрації. "
                "Спробуй збільшити --max-docs або запускати без нього."
            )

        if args.max_queries is not None:
            filtered_pairs = filtered_pairs[: args.max_queries]

        query_vectors = np.stack([item[0] for item in filtered_pairs]).astype(np.float32)
        query_ids = [item[1] for item in filtered_pairs]

        valid_backends = {"faiss_flat", "faiss_hnsw", "qdrant", "chroma", "pgvector"}
        unknown_backends = [backend_name for backend_name in args.backends if backend_name not in valid_backends]
        if unknown_backends:
            raise ValueError(f"Невідомі backends: {', '.join(unknown_backends)}")

        session_id = time.strftime("%Y%m%d_%H%M%S")
        jobs = build_jobs(args, session_id=session_id)
        results: List[dict] = []

        log(f"Документів для benchmark: {len(doc_ids)}")
        log(f"Queries для benchmark: {len(query_ids)}")
        log(f"Session ID: {session_id}")
        log(f"Прогонів: {len(jobs)}")
        log(f"Бекенди: {', '.join(args.backends)}")

        for job in jobs:
            log(f"\n=== Запуск benchmark: {job.run_name} ===")
            backend = job.factory()

            try:
                metrics = benchmark_db(
                    backend,
                    doc_vectors=doc_vectors,
                    doc_ids=doc_ids,
                    query_vectors=query_vectors,
                    query_ids=query_ids,
                    qrels=qrels,
                    top_k=TOP_K,
                )
                row = {
                    "backend": job.backend,
                    "run_name": job.run_name,
                    "hnsw_m": job.hnsw_m,
                    "hnsw_ef_construction": job.hnsw_ef_construction,
                    "hnsw_ef_search": job.hnsw_ef_search,
                    **metrics,
                }
                results.append(row)
                log(json.dumps(row, ensure_ascii=False))
            finally:
                backend.cleanup()

        save_results(Path(args.output), results)
        log(f"\nРезультати збережено у: {args.output}")
        log(f"Текстовий лог збережено у: {args.terminal_log}")
    finally:
        log_file.close()

if __name__ == "__main__":
    main()
