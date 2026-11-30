"""Text embedding backends.

* OpenAIEmbedder – OpenAI text-embedding-3-small (1536-d) via API. Default.
  Tiny install, so it fits on Vercel.
* SentenceTransformerEmbedder – semantic embeddings (all-MiniLM-L6-v2, 384-d).
  Downloads the model (~90 MB) from Hugging Face on first run.
* TfidfEmbedder – classic TF-IDF vectors. No download, works fully offline.
  Used automatically as a fallback if sentence-transformers is unavailable.

All vectors are L2-normalised so FAISS inner product == cosine similarity.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def _normalise(vecs: np.ndarray) -> np.ndarray:
    vecs = np.asarray(vecs, dtype="float32")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


class SentenceTransformerEmbedder:
    name = "sentence-transformers"

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # lazy import

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> None:  # pre-trained, nothing to fit
        return None

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, batch_size=32, show_progress_bar=False)
        return _normalise(vecs)

    def save(self, path: Path) -> None:
        return None

    def load(self, path: Path) -> None:
        return None


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, model_name: str, api_key: str):
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY / EMBEDDING_API_KEY is not set")
        from openai import OpenAI

        self.model_name = model_name
        self.client = OpenAI(api_key=api_key)

    def fit(self, texts: list[str]) -> None:
        return None

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for i in range(0, len(texts), 100):  # batch requests
            resp = self.client.embeddings.create(model=self.model_name, input=texts[i:i + 100])
            vectors.extend(d.embedding for d in resp.data)
        return _normalise(np.array(vectors))

    def save(self, path: Path) -> None:
        return None

    def load(self, path: Path) -> None:
        return None


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self, model_name: str = "tfidf"):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.model_name = "tfidf-1-2gram"
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=1
        )

    def fit(self, texts: list[str]) -> None:
        self.vectorizer.fit(texts)

    def encode(self, texts: list[str]) -> np.ndarray:
        return _normalise(self.vectorizer.transform(texts).toarray())

    def save(self, path: Path) -> None:
        with open(path / "tfidf.pkl", "wb") as f:
            pickle.dump(self.vectorizer, f)

    def load(self, path: Path) -> None:
        with open(path / "tfidf.pkl", "rb") as f:
            self.vectorizer = pickle.load(f)


def get_embedder(backend: str | None = None):
    """Return the requested embedder, falling back to TF-IDF if it can't be created."""
    from . import config

    backend = backend or config.EMBEDDING_BACKEND
    try:
        if backend == "openai":
            return OpenAIEmbedder(config.OPENAI_EMBEDDING_MODEL, config.EMBEDDING_API_KEY)
        if backend == "sentence-transformers":
            return SentenceTransformerEmbedder(config.ST_MODEL)
    except Exception as exc:  # missing key, package or model download
        log.warning("%s embeddings unavailable (%s); falling back to TF-IDF.", backend, exc)
    return TfidfEmbedder()
