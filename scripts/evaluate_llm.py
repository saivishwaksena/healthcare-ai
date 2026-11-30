"""End-to-end evaluation of the full chatbot (safety rules + RAG + LLM) on patient scenarios.

Usage
    python scripts/evaluate_llm.py                     # uses LLM_PROVIDER from .env
    python scripts/evaluate_llm.py --provider grok
    python scripts/evaluate_llm.py --provider offline  # no-LLM baseline

Metrics
    urgency accuracy (exact / within one level), under-triage and over-triage rates,
    emergency recall (with and without the rule-based safety layer),
    condition accuracy (expected condition ranked first / anywhere),
    valid structured output, citation rate, follow-up question rate, latency.

Outputs: results/llm_<provider>/triage_results.json, triage_cases.csv, triage_confusion.png
Each scenario is a fresh session. Expect ~20-40 API calls.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

parser = argparse.ArgumentParser()
parser.add_argument("--provider", choices=["openai", "grok", "groq", "gemini", "offline"])
parser.add_argument("--delay", type=float, default=0.0, help="seconds between calls (for rate limits)")
args = parser.parse_args()
if args.provider:
    os.environ["LLM_PROVIDER"] = args.provider

from app.chatbot import URGENCY_ORDER, HealthChatbot  # noqa: E402
from eval_data import TRIAGE_CASES  # noqa: E402

LEVEL = {u: i for i, u in enumerate(URGENCY_ORDER)}


def main():
    bot = HealthChatbot()
    provider = f"{bot.llm.name}" + (f" ({bot.llm.model})" if hasattr(bot.llm, "model") else "")
    out_dir = ROOT / "results" / f"llm_{bot.llm.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Provider: {provider}   Embeddings: {bot.kb.meta['embedder']}   Scenarios: {len(TRIAGE_CASES)}\n")

    rows = []
    for i, (msg, expected, keywords) in enumerate(TRIAGE_CASES):
        t = time.perf_counter()
        try:
            r = bot.chat(f"eval-{i}-{time.time()}", msg)
            err = r.get("error")
        except Exception as exc:  # keep going, count as failure
            r, err = None, str(exc)
        secs = time.perf_counter() - t
        if r is None:
            rows.append({"message": msg, "expected": expected, "predicted": "error", "model_urgency": "error",
                         "top_condition": "", "cond_top1": False, "cond_any": False, "valid": False,
                         "cited": False, "followups": 0, "seconds": round(secs, 2), "error": err})
            continue
        names = [c["name"].lower() for c in r["possible_conditions"]]
        hit = lambda name: any(k in name for k in keywords)  # noqa: E731
        rows.append({
            "message": msg, "expected": expected, "predicted": r["urgency"], "model_urgency": r["model_urgency"],
            "top_condition": r["possible_conditions"][0]["name"] if r["possible_conditions"] else "",
            "cond_top1": bool(names) and hit(names[0]), "cond_any": any(hit(n) for n in names),
            "valid": bool(r["summary"]) and r["urgency"] in LEVEL and not err,
            "cited": bool(re.search(r"\[S\d+\]", r["summary"] + " ".join(c["reason"] for c in r["possible_conditions"]))),
            "followups": len(r["follow_up_questions"]), "seconds": round(secs, 2), "error": err or "",
        })
        ok = "✓" if rows[-1]["predicted"] == expected else ("↓" if LEVEL.get(rows[-1]["predicted"], 0) < LEVEL[expected] else "↑")
        print(f" {ok} expected={expected:14s} got={rows[-1]['predicted']:14s} {secs:5.1f}s  {msg[:55]}")
        if args.delay:
            time.sleep(args.delay)

    valid_rows = [r for r in rows if r["predicted"] in LEVEL]
    n = len(rows)

    def rate(pred):
        return sum(1 for r in rows if pred(r)) / n

    emerg = [r for r in rows if r["expected"] == "emergency"]
    metrics = {
        "provider": provider, "embedder": bot.kb.meta["embedder"], "n": n,
        "urgency_exact": rate(lambda r: r["predicted"] == r["expected"]),
        "urgency_within_one": rate(lambda r: r["predicted"] in LEVEL and abs(LEVEL[r["predicted"]] - LEVEL[r["expected"]]) <= 1),
        "under_triage": rate(lambda r: r["predicted"] in LEVEL and LEVEL[r["predicted"]] < LEVEL[r["expected"]]),
        "over_triage": rate(lambda r: r["predicted"] in LEVEL and LEVEL[r["predicted"]] > LEVEL[r["expected"]]),
        "emergency_recall_full_system": sum(r["predicted"] == "emergency" for r in emerg) / len(emerg),
        "emergency_recall_model_only": sum(r["model_urgency"] == "emergency" for r in emerg) / len(emerg),
        "urgency_exact_model_only": rate(lambda r: r["model_urgency"] == r["expected"]),
        "condition_top1": rate(lambda r: r["cond_top1"]),
        "condition_any": rate(lambda r: r["cond_any"]),
        "valid_output": rate(lambda r: r["valid"]),
        "citation_rate": rate(lambda r: r["cited"]),
        "asks_followups": rate(lambda r: r["followups"] > 0),
        "latency_s_mean": statistics.mean(r["seconds"] for r in rows),
        "latency_s_p95": sorted(r["seconds"] for r in rows)[int(0.95 * (n - 1))],
        "errors": sum(1 for r in rows if r["error"]),
    }
    labels = URGENCY_ORDER
    confusion = [[sum(1 for r in valid_rows if r["expected"] == a and r["predicted"] == p) for p in labels] for a in labels]
    metrics["confusion"] = {"labels": labels, "matrix": confusion}

    (out_dir / "triage_results.json").write_text(json.dumps(metrics, indent=2))
    with open(out_dir / "triage_cases.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nUrgency exact      {metrics['urgency_exact']:.0%}   (model alone: {metrics['urgency_exact_model_only']:.0%})")
    print(f"Within one level   {metrics['urgency_within_one']:.0%}")
    print(f"Under-triage       {metrics['under_triage']:.0%}   Over-triage {metrics['over_triage']:.0%}")
    print(f"Emergency recall   {metrics['emergency_recall_full_system']:.0%}   (model alone: {metrics['emergency_recall_model_only']:.0%})")
    print(f"Condition top-1    {metrics['condition_top1']:.0%}   any: {metrics['condition_any']:.0%}")
    print(f"Valid output {metrics['valid_output']:.0%}  citations {metrics['citation_rate']:.0%}  "
          f"follow-ups {metrics['asks_followups']:.0%}  latency {metrics['latency_s_mean']:.2f}s (p95 {metrics['latency_s_p95']:.2f}s)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        short = ["Self-care", "Doctor", "Urgent", "Emergency"]
        fig, ax = plt.subplots(figsize=(4.6, 4))
        ax.imshow(confusion, cmap="Greens")
        top = max(max(r) for r in confusion) or 1
        for i in range(4):
            for j in range(4):
                ax.text(j, i, confusion[i][j], ha="center", va="center", fontsize=13,
                        color="white" if confusion[i][j] > 0.6 * top else "black")
        ax.set_xticks(range(4)); ax.set_xticklabels(short, rotation=20)
        ax.set_yticks(range(4)); ax.set_yticklabels(short)
        ax.set_xlabel("Predicted urgency"); ax.set_ylabel("Expected urgency")
        ax.set_title(f"Triage confusion — {bot.llm.name}")
        for sp in ax.spines.values():
            sp.set_visible(False)
        fig.tight_layout(); fig.savefig(out_dir / "triage_confusion.png", dpi=180); plt.close(fig)
    except ImportError:
        pass
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
