import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Write PNGs without a GUI or Tcl/Tk runtime.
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


def chart_production_latency():
    """Show network and model measurements on separate scales."""
    data = json.loads(Path("report/production_latency.json").read_text(encoding="utf-8"))
    warm = data["warm_requests"]
    cold = data["cold_start"]
    paired = data["reranking_overhead"]["additional"]
    ink, wine, muted = "#302431", "#8C294A", "#625661"
    fig = plt.figure(figsize=(10, 5.8), dpi=180)
    fig.text(.05, .91, "Production latency", weight="bold", size=20, color=ink)
    fig.text(.05, .85, f"Cloudflare Worker → D1 → Modal CPU     /     {data['model_version']}"
             f"     /     Concurrency {data['concurrency']}", color=muted, size=10)

    ax = fig.add_axes([.18, .22, .39, .44])
    fig.text(.05, .735, "Warm requests", weight="bold", size=13, color=ink)
    names = ["history", "preferences", "guest"]
    for i, name in enumerate(names):
        for shift, metric, color in [(.155, "p50_ms", "#23766F"), (-.155, "p95_ms", wine)]:
            value = warm[name][metric]
            ax.barh(2-i+shift, value, height=.27, color=color)
            ax.text(value, 2-i+shift, f"  {value:,.0f}", va="center", color=ink, size=9)
    ax.set_yticks([2, 1, 0], ["History", "Preferences", "Guest"])
    ax.set_xlim(0, max(w["p95_ms"] for w in warm.values()) * 1.25)
    ax.grid(False)
    ax.xaxis.grid(True, alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=muted, labelsize=9, pad=6)
    ax.set_xlabel("Round trip (ms)", color=muted, size=9)
    fig.text(.40, .735, "■  p50", color="#23766F", size=10)
    fig.text(.49, .735, "■  p95", color=wine, size=10)
    for y, title, sample, scale, unit, detail in [
        (.735, "Cold start", cold, 1000, "s", "History · confirmed starts"),
        (.405, "Reranking overhead", paired, 1, "ms", "Paired model timings"),
    ]:
        fig.text(.635, y, title, size=13, weight="bold", color=ink)
        fig.text(.635, y-.093, f"{sample['p95_ms']/scale:,.2f} {unit}  p95",
                 size=18, weight="bold", color=wine)
        fig.text(.635, y-.15, f"{sample['p50_ms']/scale:,.2f} {unit}  p50", size=10, color=ink)
        fig.text(.635, y-.21, f"{detail}  (n={sample['n_requests']})", size=9, color=muted)
    fig.text(.05, .045, f"{warm['history']['n_requests']} warm requests per profile. "
             "Cold starts include network time. Reranking overhead excludes network time.",
             size=9, color=muted)
    fig.savefig(FIG_DIR / "production_latency.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--latency-only", action="store_true")
    if not parser.parse_args().latency_only:
        chart_quality()
        chart_cold_start()
        chart_faiss()
    chart_production_latency()
    print(f"Charts saved to {FIG_DIR}/")
