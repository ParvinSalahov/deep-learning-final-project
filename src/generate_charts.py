import json
from pathlib import Path

import matplotlib.pyplot as plt

FIG_DIR = Path("report/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3})


# 1. Recommendation Quality Comparison (Academic H&M, 68,984 shoppers)
def chart_quality():
    methods = ["Recent\npopularity", "Two-tower\nretrieval", "Retrieval +\nreranker"]
    ndcg = [0.015757, 0.026282, 0.022001]
    map12 = [0.008748, 0.014843, 0.012477]

    x = range(len(methods))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar([i - w / 2 for i in x], ndcg, width=w, label="NDCG@12", color="#2563eb")
    ax.bar([i + w / 2 for i in x], map12, width=w, label="MAP@12", color="#f59e0b")
    ax.set_xticks(list(x))
    ax.set_xticklabels(methods)
    ax.set_ylabel("Score")
    ax.set_title("Recommendation Quality (H&M Held-out, 68,984 shoppers)")
    ax.legend()
    for i, v in enumerate(ndcg):
        ax.text(i - w / 2, v + 0.0005, f"{v:.4f}", ha="center", fontsize=8)
    for i, v in enumerate(map12):
        ax.text(i + w / 2, v + 0.0005, f"{v:.4f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "quality_comparison.png")
    plt.close(fig)


# 2. Cold-Start Performance (63,412 simulated onboarding shoppers)
def chart_cold_start():
    methods = ["Preference\nencoder", "Category\nmatching", "Trending"]
    recall200 = [0.028822, 0.034550, 0.182025]

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    bars = ax.bar(methods, recall200, color=["#6366f1", "#10b981", "#ef4444"], width=0.5)
    ax.set_ylabel("Recall@200")
    ax.set_title("Cold-Start Onboarding Performance (63,412 shoppers)")
    for b, v in zip(bars, recall200):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cold_start_performance.png")
    plt.close(fig)


# 3. FAISS Accuracy vs Speed (H&M validation, 66,624 shoppers)
def chart_faiss():
    labels = ["Exact (History)", "HNSW 1024 (History)", "Exact (Prefs)", "HNSW 1024 (Prefs)"]
    p95_ms = [7.29, 4.89, 6.22, 4.45]
    recall = [0.216607, 0.216598, 0.028127, 0.028272]
    colors = ["#1d4ed8", "#3b82f6", "#b45309", "#f59e0b"]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.scatter(p95_ms, recall, c=colors, s=160, zorder=3)
    for lbl, x, y in zip(labels, p95_ms, recall):
        ax.annotate(lbl, (x, y), textcoords="offset points", xytext=(8, 4), fontsize=8.5)
    ax.set_xlabel("In-process p95 Inference Latency (ms)")
    ax.set_ylabel("Recall@200")
    ax.set_title("FAISS Exact vs HNSW (efSearch=1024): Accuracy vs Speed")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "faiss_accuracy_vs_speed.png")
    plt.close(fig)


# 4. Production Latency (Modal HTTPS API)
def chart_production_latency():
    path = Path("report/production_latency.json")
    if not path.exists():
        print("Skipping production latency chart: report/production_latency.json not found.")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    warm = data["warm_requests"]
    names = list(warm.keys())
    avg = [warm[n]["avg_ms"] for n in names]
    p50 = [warm[n]["p50_ms"] for n in names]
    p95 = [warm[n]["p95_ms"] for n in names]

    x = range(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar([i - w for i in x], avg, width=w, label="Avg (ms)", color="#0ea5e9")
    ax.bar(list(x), p50, width=w, label="p50 (ms)", color="#10b981")
    ax.bar([i + w for i in x], p95, width=w, label="p95 (ms)", color="#ef4444")
    ax.set_xticks(list(x))
    ax.set_xticklabels([n.capitalize() for n in names])
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Production API Latency (Warm Modal Requests)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "production_latency.png")
    plt.close(fig)


if __name__ == "__main__":
    chart_quality()
    chart_cold_start()
    chart_faiss()
    chart_production_latency()
    print(f"Charts saved to {FIG_DIR}/")