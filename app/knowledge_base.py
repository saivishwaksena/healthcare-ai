"""Medical knowledge base: load -> preprocess -> chunk -> embed -> FAISS index.

Documents are Markdown files in data/medical_kb/. Each "## Section" is one
medical topic. Long sections are split into overlapping chunks. Each chunk
is prefixed with its document and section title so the embedding carries
that context ("contextual chunk headers").
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import asdict, dataclass

import faiss
import numpy as np

from . import config
from .embeddings import get_embedder

log = logging.getLogger(__name__)


@dataclass
class Chunk:
    id: int
    source: str      # file name
    document: str    # "# Title" of the file
    section: str     # "## Section" heading (the condition / topic)
    text: str        # chunk body

    @property
    def embed_text(self) -> str:
        return f"{self.document} > {self.section}\n{self.text}"


# ---------------------------------------------------------------- loading

def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_long(text: str, size: int, overlap: int) -> list[str]:
    """Split text into chunks of ~size chars on line/sentence boundaries with overlap."""
    if len(text) <= size:
        return [text]
    pieces = re.split(r"(?<=[.!?])\s+|\n", text)
    chunks, current = [], ""
    for piece in pieces:
        if not piece.strip():
            continue
        if current and len(current) + len(piece) + 1 > size:
            chunks.append(current.strip())
            current = current[-overlap:] if overlap else ""
            # start overlap at a word boundary
            current = current[current.find(" ") + 1:] if " " in current else current
        current += (" " if current else "") + piece
    if current.strip():
        chunks.append(current.strip())
    return chunks


def load_documents() -> list[Chunk]:
    chunks: list[Chunk] = []
    files = sorted(list(config.KB_DIR.glob("*.md")) + list(config.KB_DIR.glob("*.txt")))
    for path in files:
        raw = _clean(path.read_text(encoding="utf-8"))
        title_match = re.search(r"^# (.+)$", raw, flags=re.M)
        document = title_match.group(1).strip() if title_match else path.stem
        sections = re.split(r"^## ", raw, flags=re.M)
        for sec in sections[1:] if len(sections) > 1 else [raw]:
            heading, _, body = sec.partition("\n")
            heading, body = heading.strip(), _clean(body)
            if not body:
                continue
            for piece in _split_long(body, config.CHUNK_SIZE, config.CHUNK_OVERLAP):
                chunks.append(Chunk(len(chunks), path.name, document, heading, piece))
    return chunks


def _kb_fingerprint() -> str:
    h = hashlib.sha256()
    for path in sorted(config.KB_DIR.glob("*")):
        if path.suffix in {".md", ".txt"}:
            h.update(path.name.encode())
            h.update(path.read_bytes())
    model = {"openai": config.OPENAI_EMBEDDING_MODEL, "sentence-transformers": config.ST_MODEL}.get(
        config.EMBEDDING_BACKEND, "")
    h.update(f"{config.CHUNK_SIZE}-{config.CHUNK_OVERLAP}-{config.EMBEDDING_BACKEND}-{model}".encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- index

class KnowledgeBase:
    def __init__(self):
        self.embedder = None
        self.index: faiss.Index | None = None
        self.chunks: list[Chunk] = []
        self.meta: dict = {}

    # -- build / load
    def build(self, save: bool = True) -> None:
        self.chunks = load_documents()
        if not self.chunks:
            raise RuntimeError(f"No documents found in {config.KB_DIR}")
        self.embedder = get_embedder()
        texts = [c.embed_text for c in self.chunks]
        try:
            self.embedder.fit(texts)
            vectors = self.embedder.encode(texts)
        except Exception as exc:
            if self.embedder.name == "tfidf":
                raise
            # e.g. OpenAI key invalid, no credit (insufficient_quota) or no internet
            log.error("Embedding with %s failed: %s", self.embedder.name, exc)
            log.error("Falling back to TF-IDF so the app still works. Fix the key/credit and restart.")
            self.embed_error = f"{type(exc).__name__}: {exc}"[:300]
            self.embedder = get_embedder("tfidf")
            self.embedder.fit(texts)
            vectors = self.embedder.encode(texts)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.meta = {
            "fingerprint": _kb_fingerprint(),
            "embedder": self.embedder.name,
            "embedding_model": self.embedder.model_name,
            "dimension": int(vectors.shape[1]),
            "num_chunks": len(self.chunks),
            "num_documents": len({c.source for c in self.chunks}),
            "num_topics": len({(c.source, c.section) for c in self.chunks}),
        }
        if getattr(self, "embed_error", None):
            self.meta["fallback_reason"] = self.embed_error
        if save:
            self._save()
        log.info("Built FAISS index: %s", self.meta)

    def _save(self, directory=None) -> None:
        directory = directory or config.WRITABLE_INDEX_DIR
        try:
            directory.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self.index, str(directory / "kb.faiss"))
            (directory / "chunks.json").write_text(
                json.dumps([asdict(c) for c in self.chunks], indent=1), encoding="utf-8"
            )
            (directory / "meta.json").write_text(json.dumps(self.meta, indent=2))
            self.embedder.save(directory)
        except OSError as exc:  # read-only file system: keep the index in memory only
            log.warning("Could not save index to %s (%s); using it from memory.", directory, exc)

    def _load(self, directory) -> None:
        meta = json.loads((directory / "meta.json").read_text())
        if meta.get("fingerprint") != _kb_fingerprint():
            raise ValueError("knowledge base or embedding settings changed")
        embedder = get_embedder()
        if embedder.name != meta["embedder"]:
            raise ValueError(f"index was built with {meta['embedder']}, current is {embedder.name}")
        embedder.load(directory)
        self.embedder = embedder
        self.index = faiss.read_index(str(directory / "kb.faiss"))
        self.chunks = [Chunk(**c) for c in json.loads((directory / "chunks.json").read_text())]
        self.meta = meta

    def load_or_build(self) -> None:
        # 1) committed / previously saved index, 2) /tmp cache on Vercel, 3) build fresh
        for directory in dict.fromkeys([config.INDEX_DIR, config.WRITABLE_INDEX_DIR]):
            try:
                self._load(directory)
                log.info("Loaded FAISS index from %s (%d chunks, %s)", directory, len(self.chunks), self.meta["embedder"])
                return
            except Exception as exc:
                log.info("No usable index in %s (%s)", directory, exc)
        self.build()

    # -- search
    def search(self, query: str, k: int | None = None, min_score: float | None = None) -> list[dict]:
        k = k or config.TOP_K
        if min_score is None:
            min_score = config.MIN_SCORE
        if min_score is None:
            min_score = config.DEFAULT_MIN_SCORE.get(self.embedder.name, 0.1)
        if not query.strip():
            return []
        qvec = self.embedder.encode([query])
        scores, ids = self.index.search(qvec, min(k * 2, len(self.chunks)))
        results, seen_sections = [], set()
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0 or score < min_score:
                continue
            c = self.chunks[idx]
            key = (c.source, c.section)
            if key in seen_sections:  # keep the best chunk per topic for diversity
                continue
            seen_sections.add(key)
            results.append({**asdict(c), "score": round(float(score), 3)})
            if len(results) >= k:
                break
        return results


_kb: KnowledgeBase | None = None


def get_kb() -> KnowledgeBase:
    global _kb
    if _kb is None:
        kb = KnowledgeBase()
        kb.load_or_build()
        _kb = kb  # only keep it once it is fully built
    return _kb
