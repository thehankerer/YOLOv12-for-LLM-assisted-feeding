"""
rag_engine.py
-------------
Builds a FAISS vector index from nutrition_kb.json at startup.
Exposes a single retrieve(query, k) function used by the Streamlit app.

Each KB entry is converted into a natural-language document chunk before
embedding, so semantic queries (e.g. "is this meal ok for diabetics?")
retrieve relevant entries even without exact keyword matches.
"""

import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# ── Constants ─────────────────────────────────────────────────────────────────
KB_PATH = "nutrition_kb.json"
EMBED_MODEL = "all-MiniLM-L6-v2"   # 80 MB, CPU-friendly, runs fine on Jetson


def _build_chunks(kb: dict) -> list[dict]:
    """
    Convert each KB entry into a natural-language chunk.
    Richer text → better embeddings → more relevant retrieval.
    """
    chunks = []
    for food, data in kb.items():
        text = (
            f"{food} contains approximately {data['calories']} kilocalories per serving. "
            f"{data['notes']} "
            f"Dietary note: {data['warning']}"
        )
        chunks.append({"food": food, "text": text, "calories": data["calories"]})
    return chunks


class NutritionRAG:
    def __init__(self, kb_path: str = KB_PATH):
        with open(kb_path, "r") as f:
            kb = json.load(f)

        self.chunks = _build_chunks(kb)
        self.embedder = SentenceTransformer(EMBED_MODEL)

        # Embed all chunks and build a flat L2 FAISS index
        texts = [c["text"] for c in self.chunks]
        embeddings = self.embedder.encode(texts, convert_to_numpy=True)
        embeddings = embeddings.astype(np.float32)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)

    def retrieve(self, query: str, k: int = 3) -> list[dict]:
        """
        Return the top-k most semantically relevant KB chunks for query.
        Each result is a dict with keys: food, text, calories.
        """
        k = min(k, len(self.chunks))
        query_vec = self.embedder.encode([query], convert_to_numpy=True).astype(np.float32)
        _, indices = self.index.search(query_vec, k)
        return [self.chunks[i] for i in indices[0]]
