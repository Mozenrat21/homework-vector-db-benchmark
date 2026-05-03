import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


def load_jsonl(path: Path) -> list[dict]:
    """Зчитати JSONL-файл у список словників."""
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def build_text(row: dict) -> str:
    """
    Зібрати текст для ембеддингу документа або query.

    Для corpus об'єднуємо title і text.
    Для queries беремо лише text.
    """
    title = (row.get("title") or "").strip()
    text = (row.get("text") or "").strip()

    if title and text:
        return f"{title}\n{text}"
    if title:
        return title
    return text


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-нормалізувати вектори для cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.clip(norms, a_min=1e-12, a_max=None)
    return vectors / norms


def save_ids(path: Path, ids: list[str]) -> None:
    """Зберегти список ID у JSON-файл."""
    with path.open("w", encoding="utf-8") as f:
        json.dump(ids, f, ensure_ascii=False)


def main() -> None:
    """Згенерувати ембединги для вхідного JSONL-файлу та зберегти їх у .npy."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Назва embedding-моделі")
    parser.add_argument("--input", required=True, help="Шлях до input JSONL")
    parser.add_argument("--output", required=True, help="Шлях до output .npy")
    parser.add_argument("--batch-size", type=int, default=64, help="Розмір batch")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    ids_path = output_path.with_suffix(".ids.json")

    rows = load_jsonl(input_path)
    ids = [str(row["_id"]) for row in rows]
    texts = [build_text(row) for row in rows]

    print(f"Завантажено записів: {len(rows)}")
    print(f"Модель: {args.model}")

    model = SentenceTransformer(args.model)

    vectors = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )

    vectors = vectors.astype(np.float32)
    vectors = l2_normalize(vectors)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, vectors)
    save_ids(ids_path, ids)

    print(f"Збережено вектори: {output_path}")
    print(f"Збережено IDs: {ids_path}")
    print(f"Форма масиву: {vectors.shape}")
    print(f"Тип даних: {vectors.dtype}")


if __name__ == "__main__":
    main()
