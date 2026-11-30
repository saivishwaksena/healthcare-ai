"""API behind the Evaluation dashboard: run evaluations and read their results."""
from __future__ import annotations

import subprocess
import sys
import threading
import time

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from . import config

router = APIRouter(prefix="/api/eval", tags=["evaluation"])
RESULTS = config.BASE_DIR / "results"
LOG = RESULTS / "logs" / "latest.log"

_job: dict = {"running": False, "cmd": None, "started": None, "finished": None, "returncode": None}
_lock = threading.Lock()


class RunRequest(BaseModel):
    kind: str            # "retrieval" | "triage" | "all"
    target: str = ""     # embedding backend or LLM provider
    quick: bool = True   # skip the chunk-size ablation


def _summary():
    sys.path.insert(0, str(config.BASE_DIR))
    from evaluation.run_all import collect, write_markdown

    s = collect()
    if (s["retrieval"] or s["triage"]) and not config.ON_VERCEL:
        write_markdown(s)  # keep summary.md in step with the dashboard (read-only on Vercel)
    s["charts"] = sorted(str(p.relative_to(RESULTS)).replace("\\", "/") for p in RESULTS.glob("*/*.png"))
    return s


@router.get("/summary")
def summary():
    if not RESULTS.exists():
        return {"retrieval": {}, "triage": {}, "charts": [], "generated_at": None}
    return _summary()


@router.get("/options")
def options():
    sys.path.insert(0, str(config.BASE_DIR))
    from evaluation.run_all import available_backends

    return {"backends": available_backends(), "provider": config.LLM_PROVIDER,
            "can_run": not config.ON_VERCEL}


def _watch(proc: subprocess.Popen, log_file):
    proc.wait()
    log_file.close()
    with _lock:
        _job.update(running=False, finished=time.time(), returncode=proc.returncode)


@router.post("/run")
def run(req: RunRequest):
    if config.ON_VERCEL:
        raise HTTPException(400, "Run evaluations on your laptop; Vercel's file system is read-only.")
    py = sys.executable
    if req.kind == "retrieval":
        if req.target not in {"tfidf", "sentence-transformers", "openai"}:
            raise HTTPException(400, "Unknown embedding backend.")
        cmd = [py, "-u", "scripts/evaluate.py", "--backend", req.target] + (["--no-ablation"] if req.quick else [])
    elif req.kind == "triage":
        if req.target not in {"offline", "openai", "grok", "groq", "gemini"}:
            raise HTTPException(400, "Unknown provider.")
        cmd = [py, "-u", "scripts/evaluate_llm.py", "--provider", req.target, "--delay", "1.5"]
    elif req.kind == "all":
        cmd = [py, "-u", "evaluation/run_all.py"] + (["--quick"] if req.quick else [])
    else:
        raise HTTPException(400, "kind must be retrieval, triage or all")

    with _lock:
        if _job["running"]:
            raise HTTPException(409, "An evaluation is already running.")
        LOG.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(LOG, "w", encoding="utf-8")
        log_file.write(f"$ {' '.join(cmd[1:])}\n")
        log_file.flush()
        proc = subprocess.Popen(cmd, cwd=config.BASE_DIR, stdout=log_file, stderr=subprocess.STDOUT)
        _job.update(running=True, cmd=" ".join(cmd[2:]), started=time.time(), finished=None, returncode=None)
    threading.Thread(target=_watch, args=(proc, log_file), daemon=True).start()
    return {"started": True, "cmd": _job["cmd"]}


@router.get("/status")
def status():
    log = LOG.read_text(encoding="utf-8", errors="replace")[-6000:] if LOG.exists() else ""
    with _lock:
        job = dict(_job)
    if job["started"]:
        job["elapsed_s"] = int((job["finished"] or time.time()) - job["started"])
    return {**job, "log": log}
