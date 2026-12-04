"""Hybrid semantic search: dense embeddings + BM25 keywords, fused with RRF."""
import json
import re
import sys

import numpy as np
from rank_bm25 import BM25Okapi

from .config import DATA_DIR, TOP_K, USE_HYBRID
from .embeddings import embed_query

STOPWORDS = set(
    "a an and are as at be by for from how in is it of on or that the this to "
    "was what when which who why with does do did many much".split()
)
RRF_K = 60  # standard constant for Reciprocal Rank Fusion


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class Retriever:
    def __init__(self, hybrid=USE_HYBRID):
        self.hybrid = hybrid
        self.chunks = json.loads((DATA_DIR / "chunks.json").read_text(encoding="utf-8"))
        self.emb = np.load(DATA_DIR / "embeddings.npy")
        self.bm25 = BM25Okapi([tokenize(c["title"] + " " + c["text"]) for c in self.chunks])

    def search(self, question, k=TOP_K, hybrid=None):
        use_hybrid = self.hybrid if hybrid is None else hybrid
        dense = self.emb @ embed_query(question)  # cosine (vectors are normalised)
        dense_rank = np.argsort(-dense)

        if not use_hybrid:
            top = [int(i) for i in dense_rank[:k]]
        else:
            bm_rank = np.argsort(-self.bm25.get_scores(tokenize(question)))
            fused = {}
            for ranking in (dense_rank, bm_rank):
                for pos, idx in enumerate(ranking):
                    fused[int(idx)] = fused.get(int(idx), 0) + 1 / (RRF_K + pos + 1)
            top = sorted(fused, key=fused.get, reverse=True)[:k]

        return [{**self.chunks[i], "score": float(dense[i])} for i in top]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is AB-PMJAY?"
    print(f"Q: {question}\n")
    for r in Retriever().search(question):
        print(f"{r['score']:.3f} | [{r['id']}] {r['title'][:70]}")
        print(f"        {r['text'][:150]}...\n")
