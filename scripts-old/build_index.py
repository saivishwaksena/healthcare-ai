"""Rebuild the FAISS index from data/medical_kb/.

Usage:  python scripts/build_index.py
(The server also rebuilds automatically when the knowledge base changes.)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.knowledge_base import KnowledgeBase  # noqa: E402

kb = KnowledgeBase()
kb.build()
print("Index built:")
for k, v in kb.meta.items():
    print(f"  {k:16s} {v}")
