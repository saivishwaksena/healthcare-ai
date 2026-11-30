"""FastAPI server: REST API + static chat UI.

Run:  uvicorn app.main:app --reload     then open http://127.0.0.1:8000
"""
from __future__ import annotations

import io
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi import Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from . import config
from .chatbot import HealthChatbot
from .eval_api import router as eval_router
from .safety import DISCLAIMER

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

_bot: HealthChatbot | None = None


def get_bot() -> HealthChatbot:
    """Create the chatbot once per process (loads / builds the FAISS index, connects the LLM)."""
    global _bot
    if _bot is None:
        _bot = HealthChatbot()
    return _bot


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        get_bot()
    except Exception:  # don't crash the server; the error is retried on the first request
        logging.exception("Startup initialisation failed")
    yield


app = FastAPI(title="HealthCare AI", version="1.0.0", lifespan=lifespan,
              description="Multimodal RAG chatbot for preliminary healthcare assessment")


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception):
    logging.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": f"Server error: {type(exc).__name__}: {exc}"[:400]})


STATIC_DIR = config.BASE_DIR / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.include_router(eval_router)

# Evaluation charts (PNG) produced by scripts/ and evaluation/
RESULTS_DIR = config.BASE_DIR / "results"
try:
    RESULTS_DIR.mkdir(exist_ok=True)
except OSError:  # read-only file system (Vercel)
    pass
if RESULTS_DIR.exists():
    app.mount("/results", StaticFiles(directory=RESULTS_DIR), name="results")


def _prepare_image(data: bytes, content_type: str) -> dict:
    """Validate, fix orientation, downscale to <=1024px and re-encode as JPEG."""
    if content_type not in config.ALLOWED_IMAGE_TYPES:
        raise HTTPException(400, "Please upload a JPG, PNG or WEBP image.")
    if len(data) > config.MAX_IMAGE_MB * 1024 * 1024:
        raise HTTPException(400, f"Image is larger than {config.MAX_IMAGE_MB:g} MB.")
    try:
        from PIL import ImageOps

        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "The file could not be read as an image.")
    img.thumbnail((1024, 1024))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return {"bytes": buf.getvalue(), "mime": "image/jpeg"}


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/evaluation")
def evaluation_page():
    return FileResponse(STATIC_DIR / "eval.html")


@app.get("/api/status")
def status():
    bot = get_bot()
    return {
        "provider": bot.llm.name,
        "model": getattr(bot.llm, "model", "retrieval-only"),
        "vision": bot.llm.supports_vision,
        "knowledge_base": bot.kb.meta,
        "disclaimer": DISCLAIMER,
    }


@app.post("/api/chat")
async def chat(
    session_id: str = Form(...),
    message: str = Form(""),
    history: str = Form(""),
    image: UploadFile | None = File(None),
):
    if not message.strip() and image is None:
        raise HTTPException(400, "Please type a message or attach an image.")
    if len(message) > 4000:
        raise HTTPException(400, "Message is too long (max 4000 characters).")
    img = None
    if image is not None and image.filename:
        img = _prepare_image(await image.read(), image.content_type or "")
    client_history = None
    if history:
        try:
            client_history = json.loads(history)
        except json.JSONDecodeError:
            raise HTTPException(400, "Invalid history format.")
    return await run_in_threadpool(get_bot().chat, session_id, message, img, client_history)


@app.post("/api/reset")
def reset(session_id: str = Form(...)):
    get_bot().reset(session_id)
    return {"ok": True}


@app.get("/api/search")
def search(q: str, k: int = 5):
    """Inspect what the retriever returns for a query (useful for demos / viva)."""
    return {"query": q, "results": get_bot().kb.search(q, k=min(k, 10), min_score=0.0)}
