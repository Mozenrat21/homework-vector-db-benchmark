import json
from pathlib import Path

from datasets import load_dataset


DATA_DIR = Path("data")
CORPUS_PATH = DATA_DIR / "corpus.jsonl"
QUERIES_PATH = DATA_DIR / "queries.jsonl"
QRELS_PATH = DATA_DIR / "qrels.tsv"


def ensure_data_dir() -> None:
    """Створити директорію для локальних даних, якщо її ще немає."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Записати список словників у форматі JSONL."""
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_qrels_tsv(path: Path, rows: list[dict]) -> None:
    """Записати qrels у TSV-формат."""
    with path.open("w", encoding="utf-8") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for row in rows:
            f.write(f"{row['query-id']}\t{row['corpus-id']}\t{row['score']}\n")


def main() -> None:
    """Завантажити BeIR/quora і зберегти локальні файли для бенчмарку."""
    ensure_data_dir()

    corpus = load_dataset("BeIR/quora", "corpus", split="corpus")
    queries = load_dataset("BeIR/quora", "queries", split="queries")
    qrels = load_dataset("BeIR/quora-qrels", split="validation")

    corpus_rows = []
    for row in corpus:
        corpus_rows.append(
            {
                "_id": str(row["_id"]),
                "title": row.get("title") or "",
                "text": row.get("text") or "",
            }
        )

    query_rows = []
    for row in queries:
        query_rows.append(
            {
                "_id": str(row["_id"]),
                "text": row.get("text") or "",
            }
        )

    qrels_rows = []
    for row in qrels:
        qrels_rows.append(
            {
                "query-id": str(row["query-id"]),
                "corpus-id": str(row["corpus-id"]),
                "score": int(row["score"]),
            }
        )

    write_jsonl(CORPUS_PATH, corpus_rows)
    write_jsonl(QUERIES_PATH, query_rows)
    write_qrels_tsv(QRELS_PATH, qrels_rows)

    print(f"Збережено corpus: {CORPUS_PATH}")
    print(f"Збережено queries: {QUERIES_PATH}")
    print(f"Збережено qrels: {QRELS_PATH}")
    print(f"К-сть документів: {len(corpus_rows)}")
    print(f"К-сть запитів: {len(query_rows)}")
    print(f"К-сть qrels: {len(qrels_rows)}")


if __name__ == "__main__":
    main()
