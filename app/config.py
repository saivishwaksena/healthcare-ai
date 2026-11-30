"""Central configuration, read from environment variables / .env file.

Locally: put values in a .env file.  On Vercel: add them under
Project Settings -> Environment Variables (never commit real keys).
"""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

ON_VERCEL = bool(os.getenv("VERCEL"))


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


# ---- LLM provider -------------------------------------------------------
#   openai  - OpenAI (gpt-4o-mini etc.)
#   grok    - xAI Grok           (https://console.x.ai)
#   groq    - Groq, fast Llama 4 (https://console.groq.com)
#   gemini  - Google Gemini      (https://aistudio.google.com/apikey)
#   offline - no key: retrieval-only answers
LLM_PROVIDER = _env("LLM_PROVIDER", "openai").lower()

OPENAI_API_KEY = _env("OPENAI_API_KEY")
OPENAI_MODEL = _env("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_BASE_URL = _env("OPENAI_BASE_URL") or None  # e.g. http://localhost:11434/v1 for Ollama

XAI_API_KEY = _env("XAI_API_KEY") or _env("GROK_API_KEY")
XAI_MODEL = _env("XAI_MODEL", "grok-4.7")
XAI_BASE_URL = "https://api.x.ai/v1"

GROQ_API_KEY = _env("GROQ_API_KEY")
GROQ_MODEL = _env("GROQ_MODEL", "qwen/qwen3.8-27b")  # vision + JSON mode on Groq
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

GEMINI_API_KEY = _env("GEMINI_API_KEY") or _env("GOOGLE_API_KEY")
GEMINI_MODEL = _env("GEMINI_MODEL", "gemini-3.5-flash")

LLM_TEMPERATURE = float(_env("LLM_TEMPERATURE", "0.3"))

# ---- Retrieval (RAG) ----------------------------------------------------
KB_DIR = BASE_DIR / "data" / "medical_kb"
INDEX_DIR = BASE_DIR / "data" / "index"
# Vercel's file system is read-only except /tmp; a fresh index is cached there.
WRITABLE_INDEX_DIR = Path("/tmp/healthcare-ai-index") if ON_VERCEL else INDEX_DIR

#   openai                - OpenAI text-embedding-3-small (needs OPENAI_API_KEY) - default
#   sentence-transformers - local all-MiniLM-L6-v2 (free, ~90 MB download, too big for Vercel)
#   tfidf                 - keyword baseline, no download, no key
EMBEDDING_BACKEND = _env("EMBEDDING_BACKEND", "openai").lower()
OPENAI_EMBEDDING_MODEL = _env("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
# Embeddings can use a different key from the chat model (e.g. Grok for chat, OpenAI for embeddings)
EMBEDDING_API_KEY = _env("EMBEDDING_API_KEY") or OPENAI_API_KEY
ST_MODEL = _env("ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

CHUNK_SIZE = int(_env("CHUNK_SIZE", "900"))        # characters
CHUNK_OVERLAP = int(_env("CHUNK_OVERLAP", "150"))  # characters
TOP_K = int(_env("TOP_K", "4"))
# Drop weak matches. Cosine scores differ by backend, so each has its own default
# (applied in knowledge_base.py) unless MIN_SCORE is set explicitly.
MIN_SCORE = float(_env("MIN_SCORE")) if _env("MIN_SCORE") else None
DEFAULT_MIN_SCORE = {"openai": 0.2, "sentence-transformers": 0.25, "tfidf": 0.06}

# ---- Chat ---------------------------------------------------------------
MAX_HISTORY_TURNS = int(_env("MAX_HISTORY_TURNS", "6"))
MAX_IMAGE_MB = float(_env("MAX_IMAGE_MB", "4"))  # Vercel request bodies are capped at 4.5 MB
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
