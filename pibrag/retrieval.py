"""Semantic search: embed the question, rank chunks by cosine similarity."""
import json
import sys
import numpy as np

from .config import DATA_DIR, TOP_K
from .embeddings import embed_query

class Retriever:
    def __init__(self):
        self.chunks = json.loads((DATA_DIR / "chunks.json").read_text(encoding="utf-8"))
        self.emb = np.load(DATA_DIR / "embeddings.npy")

    def search(self, question, k=TOP_K):
        q = embed_query(question)
        scores = self.emb @ q  # cosine similarity (vectors are normalised)
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is AB-PMJAY?"
    print(f"Q: {question}\n")
    for r in Retriever().search(question):
        print(f"{r['score']:.3f} | [{r['id']}] {r['title'][:70]}")
        print(f"        {r['text'][:150]}...\n")
