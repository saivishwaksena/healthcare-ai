"""Evaluate retrieval (RAG) and the safety layer. Writes tables + charts to results/.

Usage
    python scripts/evaluate.py                    # uses EMBEDDING_BACKEND from .env
    python scripts/evaluate.py --backend tfidf    # force a backend
    python scripts/evaluate.py --backend openai

Outputs (results/<backend>/)
    retrieval_results.json   all metrics
    retrieval_cases.csv      per-query ranks
    *.png                    charts for the report
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

parser = argparse.ArgumentParser()
parser.add_argument("--backend", choices=["openai", "tfidf", "sentence-transformers"])
parser.add_argument("--no-ablation", action="store_true", help="skip chunk-size ablation (saves API calls)")
args = parser.parse_args()
if args.backend:
    os.environ["EMBEDDING_BACKEND"] = args.backend

from app import config  # noqa: E402
from app.knowledge_base import KnowledgeBase, load_documents  # noqa: E402
from app.safety import check_red_flags  # noqa: E402
from eval_data import (EMERGENCY_MSGS, HELDOUT_EMERGENCY_MSGS, HELDOUT_SAFE_MSGS,  # noqa: E402
                       RETRIEVAL_CASES, SAFE_MSGS)

KS = [1, 3, 5]


def section_to_category() -> dict[str, str]:
    return {c.section: c.document for c in load_documents()}


def eval_retrieval(kb: KnowledgeBase, cases, k_max=5):
    rows, latencies = [], []
    for query, expected in cases:
        t = time.perf_counter()
        res = kb.search(query, k=k_max, min_score=0.0)
        latencies.append((time.perf_counter() - t) * 1000)
        sections = [r["section"] for r in res]
        rank = sections.index(expected) + 1 if expected in sections else None
        rows.append({"query": query, "expected": expected, "rank": rank,
                     "top1": sections[0] if sections else "", "top1_score": res[0]["score"] if res else 0})
    n = len(rows)
    metrics = {f"hit@{k}": sum(1 for r in rows if r["rank"] and r["rank"] <= k) / n for k in KS}
    metrics["mrr"] = sum(1 / r["rank"] for r in rows if r["rank"]) / n
    metrics["latency_ms_mean"] = statistics.mean(latencies)
    metrics["latency_ms_p95"] = sorted(latencies)[int(0.95 * (n - 1))]
    return metrics, rows


def eval_safety(emergency=EMERGENCY_MSGS, safe=SAFE_MSGS):
    tp = [m for m in emergency if check_red_flags(m)]
    fn = [m for m in emergency if not check_red_flags(m)]
    fp = [m for m in safe if check_red_flags(m)]
    tn = len(safe) - len(fp)
    precision = len(tp) / (len(tp) + len(fp)) if tp or fp else 0
    recall = len(tp) / len(emergency)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {
        "tp": len(tp), "fn": len(fn), "fp": len(fp), "tn": tn,
        "precision": precision, "recall": recall, "specificity": tn / len(safe), "f1": f1,
        "accuracy": (len(tp) + tn) / (len(emergency) + len(safe)),
        "missed": fn, "false_alarms": fp,
    }


def main():
    backend = config.EMBEDDING_BACKEND
    out_dir = ROOT / "results" / backend
    out_dir.mkdir(parents=True, exist_ok=True)
    cats = section_to_category()

    # ---- main retrieval run (default chunking)
    kb = KnowledgeBase()
    t = time.perf_counter()
    kb.build(save=False)
    build_s = time.perf_counter() - t
    actual = kb.meta["embedder"]
    if actual != backend:
        print(f"WARNING: requested {backend} but {actual} was used (missing key/package?)")
    main_metrics, rows = eval_retrieval(kb, RETRIEVAL_CASES)

    # ---- per-category breakdown
    per_cat = {}
    for r in rows:
        c = cats[r["expected"]]
        d = per_cat.setdefault(c, {"n": 0, "hit1": 0, "hit3": 0})
        d["n"] += 1
        d["hit1"] += bool(r["rank"] == 1)
        d["hit3"] += bool(r["rank"] and r["rank"] <= 3)

    # ---- ablation: chunk size
    ablation = []
    if not args.no_ablation:
        orig = (config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        for size, overlap in [(300, 50), (600, 100), (900, 150), (1500, 200)]:
            config.CHUNK_SIZE, config.CHUNK_OVERLAP = size, overlap
            kb_a = KnowledgeBase()
            kb_a.build(save=False)
            m, _ = eval_retrieval(kb_a, RETRIEVAL_CASES)
            ablation.append({"chunk_size": size, "overlap": overlap, "chunks": kb_a.meta["num_chunks"], **m})
            print(f"  ablation chunk={size:5d}: chunks={kb_a.meta['num_chunks']:3d} "
                  f"hit@1={m['hit@1']:.3f} hit@3={m['hit@3']:.3f} mrr={m['mrr']:.3f}")
        config.CHUNK_SIZE, config.CHUNK_OVERLAP = orig

    safety = eval_safety()
    safety_heldout = eval_safety(HELDOUT_EMERGENCY_MSGS, HELDOUT_SAFE_MSGS)

    results = {
        "embedder": actual, "embedding_model": kb.meta["embedding_model"], "dimension": kb.meta["dimension"],
        "kb": {k: kb.meta[k] for k in ("num_documents", "num_topics", "num_chunks")},
        "index_build_seconds": round(build_s, 2), "n_queries": len(RETRIEVAL_CASES),
        "retrieval": main_metrics, "per_category": per_cat, "chunk_ablation": ablation, "safety": safety,
        "safety_heldout": safety_heldout,
    }
    (out_dir / "retrieval_results.json").write_text(json.dumps(results, indent=2))
    with open(out_dir / "retrieval_cases.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- console report
    print(f"\nEmbedder: {actual} ({kb.meta['embedding_model']}, {kb.meta['dimension']}-d), "
          f"{kb.meta['num_chunks']} chunks, {len(RETRIEVAL_CASES)} queries")
    for r in rows:
        mark = "✓" if r["rank"] == 1 else ("~" if r["rank"] else "✗")
        print(f" {mark} rank={r['rank'] or '-':<2} {r['query'][:58]:58s} -> {r['top1'][:40]}")
    m = main_metrics
    print(f"\nRETRIEVAL  Hit@1={m['hit@1']:.1%}  Hit@3={m['hit@3']:.1%}  Hit@5={m['hit@5']:.1%}  "
          f"MRR={m['mrr']:.3f}  latency={m['latency_ms_mean']:.1f} ms")
    for label, s in [("SAFETY (tuning set)", safety), ("SAFETY (held-out)", safety_heldout)]:
        print(f"{label:20s} precision={s['precision']:.1%}  recall={s['recall']:.1%}  F1={s['f1']:.3f}  "
              f"(TP={s['tp']} FN={s['fn']} FP={s['fp']} TN={s['tn']})")
        for m in s["missed"]:
            print("    missed:", m)
        for m in s["false_alarms"]:
            print("    false alarm:", m)
    s = safety
    if False:
        print(f"SAFETY     precision={s['precision']:.1%}  recall={s['recall']:.1%}  F1={s['f1']:.3f}  "
          f"(TP={s['tp']} FN={s['fn']} FP={s['fp']} TN={s['tn']})")

    make_charts(results, out_dir)
    print(f"\nSaved results and charts to {out_dir}")


def make_charts(res, out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(pip install matplotlib to generate charts)")
        return
    teal, grey = "#0f766e", "#9aa5b1"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # 1. Hit@k
    r = res["retrieval"]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    vals = [r["hit@1"], r["hit@3"], r["hit@5"], r["mrr"]]
    bars = ax.bar(["Hit@1", "Hit@3", "Hit@5", "MRR"], vals, color=teal, width=0.55)
    ax.bar_label(bars, labels=[f"{v:.2f}" for v in vals], padding=3)
    ax.set_ylim(0, 1.1)
    ax.set_title(f"Retrieval quality ({res['embedder']}, n={res['n_queries']})")
    fig.tight_layout(); fig.savefig(out_dir / "retrieval_hitk.png", dpi=180); plt.close(fig)

    # 2. Per category
    pc = res["per_category"]
    names = list(pc)
    nice = {"Head": "Head, Eye, Ear & Dental", "Emergencies": "Emergencies & First Aid",
            "Mental Health": "Mental Health & General"}
    short = []
    for n in names:
        base = n.split(" (")[0].replace(" Conditions", "").replace(" and ", " & ")
        short.append(nice.get(base.split(",")[0], base))
    h1 = [pc[n]["hit1"] / pc[n]["n"] for n in names]
    h3 = [pc[n]["hit3"] / pc[n]["n"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    y = range(len(names))
    ax.barh([i + 0.2 for i in y], h3, height=0.4, color=grey, label="Hit@3")
    ax.barh([i - 0.2 for i in y], h1, height=0.4, color=teal, label="Hit@1")
    ax.set_yticks(list(y)); ax.set_yticklabels(short); ax.invert_yaxis(); ax.set_xlim(0, 1.05)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    ax.set_title("Retrieval accuracy by knowledge-base category")
    fig.tight_layout(); fig.savefig(out_dir / "retrieval_by_category.png", dpi=180); plt.close(fig)

    # 3. Chunk ablation
    if res["chunk_ablation"]:
        ab = res["chunk_ablation"]
        fig, ax = plt.subplots(figsize=(5, 3.2))
        xs = [a["chunk_size"] for a in ab]
        ax.plot(xs, [a["hit@1"] for a in ab], "o-", color=teal, label="Hit@1")
        ax.plot(xs, [a["mrr"] for a in ab], "s--", color=grey, label="MRR")
        ax.set_xlabel("Chunk size (characters)"); ax.set_ylim(0, 1.05); ax.legend(frameon=False)
        ax.set_title("Effect of chunk size on retrieval")
        fig.tight_layout(); fig.savefig(out_dir / "chunk_ablation.png", dpi=180); plt.close(fig)

    # 4. Safety confusion matrices (tuning vs held-out)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
    for ax, key, title in [(axes[0], "safety", "Tuning set (n=50)"), (axes[1], "safety_heldout", "Held-out set (n=20)")]:
        s = res[key]
        mat = [[s["tp"], s["fn"]], [s["fp"], s["tn"]]]
        ax.imshow(mat, cmap="Greens", vmin=0, vmax=max(max(r) for r in mat))
        for i in range(2):
            for j in range(2):
                ax.text(j, i, mat[i][j], ha="center", va="center", fontsize=16,
                        color="white" if mat[i][j] > 0.6 * max(max(r) for r in mat) else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Alert", "No alert"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Emergency", "Non-emerg."])
        ax.set_xlabel("Predicted"); ax.set_title(title)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("Actual")
    fig.suptitle("Rule-based red-flag detector")
    fig.tight_layout(); fig.savefig(out_dir / "safety_confusion.png", dpi=180); plt.close(fig)


if __name__ == "__main__":
    main()
