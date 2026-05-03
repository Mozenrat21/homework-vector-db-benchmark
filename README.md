# Vector DB Benchmark Lab

## Що це

Це навчальний benchmark для порівняння 5 vector search backend на задачі semantic search.

Мета: виміряти якість пошуку, швидкість, розмір індексу та обрати найкращий варіант для RAG / semantic search системи.

Порівнюються:

| Backend | Роль |
|---|---|
| FAISS Flat | точний baseline |
| FAISS HNSW | швидкий локальний ANN-пошук |
| Qdrant | production-like vector DB через Docker |
| Chroma | локальний persistent vector store |
| pgvector | vector search у PostgreSQL |

---

## Архітектура

```text
BeIR/quora dataset
        ↓
load_data.py
        ↓
corpus.jsonl / queries.jsonl / qrels.tsv
        ↓
embed.py
        ↓
BAAI/bge-small-en-v1.5 embeddings
        ↓
runner.py
        ↓
FAISS Flat / FAISS HNSW / Qdrant / Chroma / pgvector
        ↓
metrics.py
        ↓
Recall@10, MRR@10, latency, index time, disk size
        ↓
plot.py
        ↓
results.csv + графіки
```

---

## Dataset

Використовується dataset:

```text
BeIR/quora
```

Повний dataset:

```text
~523K документів
~10K queries
```

У цьому запуску використано:

```text
150000 документів
1500 queries
```

---

## Embedding model

```text
BAAI/bge-small-en-v1.5
```

Параметри:

```text
384 dimensions
local model
L2-normalized vectors
cosine similarity
```

---

## Метрики

| Тип | Метрики |
|---|---|
| Якість | Recall@10, MRR@10 |
| Швидкість | Indexing time, latency p50 / p95 / p99 |
| Ресурси | Disk size |

---

## Структура проєкту

```text
homework-vector-db-benchmark/
├── README.md
├── requirements.txt
├── docker-compose.yml
├── .env.example
├── data/
│   └── .gitignore
├── src/
│   ├── __init__.py
│   ├── load_data.py
│   ├── embed.py
│   ├── metrics.py
│   ├── runner.py
│   ├── plot.py
│   └── benchmarks/
│       ├── base.py
│       ├── faiss_flat.py
│       ├── faiss_hnsw.py
│       ├── qdrant_db.py
│       ├── chroma_db.py
│       └── pgvector_db.py
└── results/
    ├── results.csv
    ├── results_table.png
    ├── pareto_frontier.png
    ├── latency_distribution.png
    ├── disk_size_chart.png
    ├── benchmark_terminal.txt
    └── benchmark_terminal.png
```

---

## Як запустити

### 1. Створити virtual environment

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

Linux / macOS:

```bash
source .venv/bin/activate
```

---

### 2. Встановити залежності

```bash
pip install -r requirements.txt
```

---

### 3. Запустити Docker

```bash
docker compose up -d
docker compose ps
```

Очікувані сервіси:

```text
hw_qdrant
hw_pgvector
```

---

### 4. Завантажити dataset

```bash
python -m src.load_data
```

---

### 5. Згенерувати embeddings

```bash
python -m src.embed --model BAAI/bge-small-en-v1.5 --input data/corpus.jsonl --output data/corpus_embeddings.npy
python -m src.embed --model BAAI/bge-small-en-v1.5 --input data/queries.jsonl --output data/query_embeddings.npy
```

---

### 6. Запустити benchmark

```bash
python -m src.runner --max-docs 150000 --max-queries 1500 --output results/results.csv --terminal-log results/benchmark_terminal.txt
```

---

### 7. Згенерувати графіки

```bash
python -m src.plot --input results/results.csv --output results/
```

---

### 8. Зупинити Docker

```bash
docker compose down
```

---

## Результати

Benchmark виконано на:

```text
150000 документів
1500 queries
5 backend-ів
9 прогонів
```

| Backend | Run | Recall@10 | MRR@10 | p95 ms | Disk MB |
|---|---|---:|---:|---:|---:|
| Chroma | chroma_m16_efc100_efs32 | 0.9672 | 0.9111 | 2.111 | 267.0 |
| FAISS Flat | faiss_flat | 0.9725 | 0.9148 | 26.635 | 219.7 |
| FAISS HNSW | faiss_hnsw_m32_efc200_efs32 | 0.9725 | 0.9148 | 0.282 | 258.7 |
| FAISS HNSW | faiss_hnsw_m32_efc200_efs64 | 0.9725 | 0.9148 | 0.552 | 258.7 |
| FAISS HNSW | faiss_hnsw_m32_efc200_efs128 | 0.9725 | 0.9148 | 0.861 | 258.7 |
| pgvector | pgvector_m16_efc64_efs32 | 0.9658 | 0.9089 | 79.500 | 292.7 |
| pgvector | pgvector_m16_efc64_efs64 | 0.9718 | 0.9141 | 136.927 | 292.7 |
| pgvector | pgvector_m16_efc64_efs128 | 0.9718 | 0.9141 | 257.328 | 292.7 |
| Qdrant | qdrant_m32_efc200_efs64 | 0.9718 | 0.9141 | 31.315 | 532.4 |

---

## Короткий висновок

### Найкращий локальний варіант

```text
FAISS HNSW
```

Параметри:

```text
m = 32
ef_construction = 200
ef_search = 32
```

Результат:

```text
Recall@10 = 0.9725
MRR@10 = 0.9148
p95 latency = 0.282 ms
```

FAISS HNSW дав якість як у FAISS Flat, але працює значно швидше.

---

### Найкращий production-like варіант

```text
Qdrant
```

Параметри:

```text
m = 32
ef_construction = 200
ef_search = 64
```

Результат:

```text
Recall@10 = 0.9718
MRR@10 = 0.9141
p95 latency = 31.315 ms
```

Qdrant повільніший за FAISS HNSW, але краще підходить для production RAG-системи, бо працює як окремий сервіс через Docker і має API.

---

## Чому не full dataset

Повний dataset має приблизно `523K` документів.

У цій роботі використано `150K` документів через обмеження локального ноутбука:

- повний benchmark займає значно більше часу;
- Qdrant і pgvector довго будують індекси;
- embeddings та індекси займають багато місця;
- для ДЗ було важливо показати повний pipeline, 5 backend-ів, метрики, графіки та висновки.

Для запуску на повному dataset треба прибрати обмеження:

```bash
python -m src.runner --output results/results.csv --terminal-log results/benchmark_terminal.txt
```

---

## Фінальний висновок

У проєкті реалізовано повний benchmark pipeline:

```text
Dataset → Embeddings → Vector DB → Search → Metrics → Charts
```

Було протестовано 5 backend-ів:

```text
FAISS Flat
FAISS HNSW
Qdrant
Chroma
pgvector
```

Висновок:

```text
FAISS HNSW — найкращий для локального швидкого semantic search.
Qdrant — найкращий для production-like RAG-системи.
pgvector — корисний, якщо потрібна інтеграція з PostgreSQL.
Chroma — зручна для локальних MVP і прототипів.
```