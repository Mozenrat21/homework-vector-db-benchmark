import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def display_label(row: pd.Series) -> str:
    """Повернути label для графіків і таблиць."""
    if "run_name" in row and pd.notna(row["run_name"]) and str(row["run_name"]).strip():
        return str(row["run_name"])
    return str(row["backend"])


def figure_width(num_rows: int) -> float:
    """Підібрати ширину фігури під кількість серій."""
    return max(10.0, min(24.0, 1.2 * max(num_rows, 1)))


def pareto_frontier(df: pd.DataFrame) -> pd.DataFrame:
    """Повернути недоміновані точки для recall vs latency."""
    sorted_df = df.sort_values(["latency_p95_ms", "recall_at_10"], ascending=[True, False]).copy()

    frontier_rows = []
    best_recall = -np.inf
    for _, row in sorted_df.iterrows():
        recall = float(row["recall_at_10"])
        if recall > best_recall:
            frontier_rows.append(row)
            best_recall = recall

    if not frontier_rows:
        return sorted_df.iloc[0:0]

    frontier = pd.DataFrame(frontier_rows)
    return frontier.sort_values("latency_p95_ms")


def plot_pareto(df: pd.DataFrame, output_path: Path) -> None:
    """Побудувати графік recall vs latency."""
    plt.figure(figsize=(10, 6))
    backend_names = list(dict.fromkeys(df["backend"].tolist()))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(backend_names), 1)))
    color_map = {backend: colors[idx] for idx, backend in enumerate(backend_names)}

    for _, row in df.iterrows():
        label = display_label(row)
        color = color_map[row["backend"]]
        plt.scatter(row["latency_p95_ms"], row["recall_at_10"], s=120, color=color)
        plt.text(
            row["latency_p95_ms"],
            row["recall_at_10"],
            f" {label}",
            fontsize=10,
            va="center",
        )

    frontier = pareto_frontier(df)
    if not frontier.empty:
        plt.plot(
            frontier["latency_p95_ms"],
            frontier["recall_at_10"],
            linestyle="--",
            linewidth=1.5,
            color="black",
            label="Pareto frontier",
        )

    plt.xlabel("Latency p95 (ms)")
    plt.ylabel("Recall@10")
    plt.title("Pareto Frontier: Recall vs Latency")
    plt.grid(True, alpha=0.3)
    if not frontier.empty:
        plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_latency(df: pd.DataFrame, output_path: Path) -> None:
    """Побудувати порівняння latency p50/p95/p99."""
    plot_df = df.copy()
    plot_df["label"] = plot_df.apply(display_label, axis=1)
    plot_df = plot_df.set_index("label")[["latency_p50_ms", "latency_p95_ms", "latency_p99_ms"]]
    plot_df.plot(kind="bar", figsize=(figure_width(len(plot_df)), 6))
    plt.title("Latency Comparison")
    plt.ylabel("Latency (ms)")
    plt.xlabel("Run")
    plt.xticks(rotation=35, ha="right")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_disk_size(df: pd.DataFrame, output_path: Path) -> None:
    """Побудувати графік розміру індексу на диску."""
    plot_df = df.copy()
    plot_df["label"] = plot_df.apply(display_label, axis=1)

    plt.figure(figsize=(figure_width(len(plot_df)), 6))
    plt.bar(plot_df["label"], plot_df["disk_mb"])
    plt.title("Disk Size Comparison")
    plt.ylabel("Disk Size (MB)")
    plt.xlabel("Run")
    plt.xticks(rotation=35, ha="right")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_results_table(df: pd.DataFrame, output_path: Path) -> None:
    """Зберегти PNG-таблицю з підсумковими метриками."""
    table_df = df.copy()
    table_df["label"] = table_df.apply(display_label, axis=1)
    table_df = table_df[
        [
            "label",
            "backend",
            "hnsw_m",
            "hnsw_ef_construction",
            "hnsw_ef_search",
            "recall_at_10",
            "mrr_at_10",
            "latency_p50_ms",
            "latency_p95_ms",
            "latency_p99_ms",
            "index_time_sec",
            "disk_mb",
        ]
    ].copy()
    table_df = table_df.rename(columns={"label": "run_name"})

    numeric_columns = [
        "recall_at_10",
        "mrr_at_10",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "index_time_sec",
        "disk_mb",
    ]
    for column in numeric_columns:
        table_df[column] = table_df[column].map(lambda value: f"{value:.3f}" if pd.notna(value) else "")

    for column in ["hnsw_m", "hnsw_ef_construction", "hnsw_ef_search"]:
        table_df[column] = table_df[column].fillna("").astype(str)

    height = max(2.5, 0.45 * len(table_df) + 1.5)
    fig, ax = plt.subplots(figsize=(18, height))
    ax.axis("off")
    table = ax.table(
        cellText=table_df.values,
        colLabels=table_df.columns,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.3)
    plt.title("Benchmark Results Table")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def main() -> None:
    """Зчитати результати benchmark і згенерувати графіки."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Шлях до CSV з результатами")
    parser.add_argument("--output", required=True, help="Директорія для збереження графіків")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    sort_columns = [column for column in ["backend", "latency_p95_ms", "recall_at_10"] if column in df.columns]
    ascending = [True, True, False][: len(sort_columns)]
    df = df.sort_values(sort_columns, ascending=ascending)

    plot_pareto(df, output_dir / "pareto_frontier.png")
    plot_latency(df, output_dir / "latency_distribution.png")
    plot_disk_size(df, output_dir / "disk_size_chart.png")
    plot_results_table(df, output_dir / "results_table.png")

    print(f"Графіки збережено у: {output_dir}")


if __name__ == "__main__":
    main()
