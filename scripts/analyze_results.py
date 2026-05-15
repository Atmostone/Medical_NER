"""Aggregate extraction CSVs + judge summaries → tables and plots."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ner.metrics import evaluate_csv

EXTRACTIONS_DIR = ROOT / "results" / "extractions"
SILVER_PATH = ROOT / "data" / "silver_entities.jsonl"
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"


def _silver_metrics_table() -> pd.DataFrame:
    rows = []
    for csv in sorted(EXTRACTIONS_DIR.glob("*.csv")):
        for r in evaluate_csv(csv, SILVER_PATH):
            r["csv"] = csv.name
            rows.append(r)
    return pd.DataFrame(rows)


def _throughput_table() -> pd.DataFrame:
    summary = ROOT / "results" / "benchmark_summary.json"
    if not summary.exists():
        return pd.DataFrame()
    data = json.loads(summary.read_text())
    rows = []
    for s in data:
        mon = s.get("monitor", {}) or {}
        rows.append({
            "model": s["model"], "quant": s["quant"], "parallel": s["parallel"],
            "wall_s": s["wall_seconds"],
            "rps": s["throughput_records_per_s"],
            "tps": s["throughput_tokens_per_s"],
            "peak_vram_mb": mon.get("peak_vram_mb", 0),
            "peak_ram_mb": mon.get("peak_ram_mb", 0),
        })
    return pd.DataFrame(rows)


def _judge_table() -> pd.DataFrame:
    judge_summary = ROOT / "results" / "judge_summary.json"
    if not judge_summary.exists():
        return pd.DataFrame()
    data = json.loads(judge_summary.read_text())
    return pd.DataFrame(data)


def _plot_throughput(df: pd.DataFrame) -> None:
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for (model, quant), grp in df.groupby(["model", "quant"]):
        grp = grp.sort_values("parallel")
        ax.plot(grp["parallel"], grp["tps"], marker="o",
                label=f"{model} / {quant}")
    ax.set_xlabel("client concurrency (--parallel)")
    ax.set_ylabel("tokens/sec (completion)")
    ax.set_title("Throughput vs concurrency")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8])
    ax.set_xticklabels(["1", "2", "4", "8"])
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "throughput_vs_parallel.png", dpi=130)
    plt.close(fig)


def _plot_f1_by_type(df: pd.DataFrame) -> None:
    if df.empty:
        return
    p1 = df[df["parallel"] == 1].copy()
    if p1.empty:
        p1 = df.copy()
    p1["config"] = p1["model"] + "/" + p1["quant"]
    pivot = p1.pivot_table(
        index="type", columns="config", values="f1", aggfunc="first"
    )
    types_order = ["SYMPTOM", "DIAGNOSIS", "MEDICATION", "DOSAGE",
                   "DURATION", "SIDE_EFFECT", "MICRO"]
    pivot = pivot.reindex([t for t in types_order if t in pivot.index])

    fig, ax = plt.subplots(figsize=(10, 5))
    pivot.plot(kind="bar", ax=ax, rot=0)
    ax.set_ylabel("F1 vs silver (substring match)")
    ax.set_title("F1 by entity type — silver baseline")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="config", fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "f1_by_type_silver.png", dpi=130)
    plt.close(fig)


def main() -> int:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("THROUGHPUT")
    print("=" * 70)
    tp = _throughput_table()
    if not tp.empty:
        print(tp.to_string(index=False))
        tp.to_csv(RESULTS_DIR / "throughput.csv", index=False)
        _plot_throughput(tp)
    else:
        print("(no benchmark_summary.json)")

    print("\n" + "=" * 70)
    print("SILVER P/R/F1")
    print("=" * 70)
    sv = _silver_metrics_table()
    if not sv.empty:
        sv.to_csv(RESULTS_DIR / "silver_metrics.csv", index=False)
        # Print micro per config
        micro = sv[sv["type"] == "MICRO"][[
            "model", "quant", "parallel", "precision", "recall", "f1"
        ]]
        print(micro.to_string(index=False))
        _plot_f1_by_type(sv)
    else:
        print("(no extraction CSVs)")

    print("\n" + "=" * 70)
    print("GLM JUDGE")
    print("=" * 70)
    jdg = _judge_table()
    if not jdg.empty:
        cols = ["csv", "n_extracted", "n_judged", "n_correct",
                "n_spurious", "n_missed_by_judge",
                "judge_accuracy", "judge_soft_accuracy"]
        cols = [c for c in cols if c in jdg.columns]
        print(jdg[cols].to_string(index=False))
        jdg.to_csv(RESULTS_DIR / "judge.csv", index=False)
    else:
        print("(no judge_summary.json)")

    print("\nDone. Plots in results/plots/, CSVs in results/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
