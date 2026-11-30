"""Collect ALL evaluation results in one go and write a summary.

Usage (from the project folder, venv active):
    python evaluation/run_all.py                 # everything that your .env allows
    python evaluation/run_all.py --quick         # skip the chunk-size ablation
    python evaluation/run_all.py --only retrieval
    python evaluation/run_all.py --only triage

What it runs
    Retrieval + safety:  tfidf always; sentence-transformers if installed; openai if a key is set
    End-to-end triage:   offline baseline always; plus the provider in LLM_PROVIDER (if not offline)

Outputs
    results/<backend>/...           retrieval metrics, per-query CSV, charts
    results/llm_<provider>/...      triage metrics, per-case CSV, confusion chart
    results/summary.json            every metric in one file (read by the Evaluation dashboard)
    results/summary.md              tables ready to paste into your report
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"


def available_backends() -> list[str]:
    from app import config

    backends = ["tfidf"]
    if importlib.util.find_spec("sentence_transformers"):
        backends.append("sentence-transformers")
    if config.EMBEDDING_API_KEY:
        backends.append("openai")
    return backends


def configured_provider() -> str:
    from app import config

    return config.LLM_PROVIDER


def run(cmd: list[str]) -> bool:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    t = time.time()
    code = subprocess.call(cmd, cwd=ROOT)
    print(f"  -> {'OK' if code == 0 else f'FAILED (exit {code})'} in {time.time() - t:.0f}s", flush=True)
    return code == 0


def collect() -> dict:
    """Read every results file into one summary (also used by the dashboard API)."""
    summary = {"retrieval": {}, "triage": {}, "generated_at": time.strftime("%Y-%m-%d %H:%M")}
    for f in sorted(RESULTS.glob("*/retrieval_results.json")):
        summary["retrieval"][f.parent.name] = json.loads(f.read_text())
    for f in sorted(RESULTS.glob("llm_*/triage_results.json")):
        summary["triage"][f.parent.name.removeprefix("llm_")] = json.loads(f.read_text())
    return summary


def pct(x):
    return f"{x * 100:.1f}%" if isinstance(x, (int, float)) else "–"


def write_markdown(s: dict) -> str:
    lines = [f"# HealthCare AI — evaluation summary", f"Generated {s['generated_at']}", ""]
    if s["retrieval"]:
        lines += ["## Retrieval (60 patient-style queries)", "",
                  "| Embeddings | Dim | Hit@1 | Hit@3 | Hit@5 | MRR | Latency (ms) |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for name, r in s["retrieval"].items():
            m = r["retrieval"]
            lines.append(f"| {r['embedder']} ({r['embedding_model']}) | {r['dimension']} | {pct(m['hit@1'])} | "
                         f"{pct(m['hit@3'])} | {pct(m['hit@5'])} | {m['mrr']:.3f} | {m['latency_ms_mean']:.1f} |")
        any_r = next(iter(s["retrieval"].values()))
        lines += ["", "## Safety rules (red-flag detector)", "",
                  "| Test set | TP | FN | FP | TN | Precision | Recall | F1 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for label, key in [("Tuning (50)", "safety"), ("Held-out (20)", "safety_heldout")]:
            if key in any_r:
                x = any_r[key]
                lines.append(f"| {label} | {x['tp']} | {x['fn']} | {x['fp']} | {x['tn']} | {pct(x['precision'])} | "
                             f"{pct(x['recall'])} | {x['f1']:.3f} |")
    if s["triage"]:
        names = list(s["triage"])
        lines += ["", "## End-to-end triage (20 scenarios)", "",
                  "| Metric | " + " | ".join(s["triage"][n]["provider"] for n in names) + " |",
                  "| --- |" + " --- |" * len(names)]
        rows = [("Urgency exact", "urgency_exact"), ("Within one level", "urgency_within_one"),
                ("Under-triage (lower is better)", "under_triage"), ("Over-triage", "over_triage"),
                ("Emergency recall (full system)", "emergency_recall_full_system"),
                ("Emergency recall (model only)", "emergency_recall_model_only"),
                ("Condition top-1", "condition_top1"), ("Condition anywhere", "condition_any"),
                ("Valid output", "valid_output"), ("Citations", "citation_rate"), ("Follow-up questions", "asks_followups")]
        for label, key in rows:
            lines.append(f"| {label} | " + " | ".join(pct(s["triage"][n].get(key)) for n in names) + " |")
        lines.append("| Mean latency (s) | " + " | ".join(f"{s['triage'][n]['latency_s_mean']:.2f}" for n in names) + " |")
    md = "\n".join(lines) + "\n"
    (RESULTS / "summary.md").write_text(md, encoding="utf-8")
    (RESULTS / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["retrieval", "triage"])
    ap.add_argument("--quick", action="store_true", help="skip chunk-size ablation")
    ap.add_argument("--delay", type=float, default=1.5, help="seconds between AI calls (free-tier rate limits)")
    args = ap.parse_args()
    py = sys.executable
    RESULTS.mkdir(exist_ok=True)

    if args.only in (None, "retrieval"):
        for b in available_backends():
            cmd = [py, "scripts/evaluate.py", "--backend", b]
            if args.quick:
                cmd.append("--no-ablation")
            run(cmd)
    if args.only in (None, "triage"):
        run([py, "scripts/evaluate_llm.py", "--provider", "offline"])
        provider = configured_provider()
        if provider != "offline":
            run([py, "scripts/evaluate_llm.py", "--provider", provider, "--delay", str(args.delay)])

    print("\n" + write_markdown(collect()))
    print(f"Summary written to {RESULTS / 'summary.md'}  (open the app's Evaluation page to see it)")


if __name__ == "__main__":
    main()
