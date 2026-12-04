"""Turn text into vectors with a sentence-transformers model."""
import numpy as np
from sentence_transformers import SentenceTransformer

from .config import EMBED_MODEL, QUERY_PREFIX

_model = None


def get_model():
    """Load the model once and reuse it."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
        _model.max_seq_length = 512  # chunks are up to ~500 words
    return _model


def _encode(texts):
    return get_model().encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    ).astype(np.float32)


def embed_documents(texts):
    """Embed chunks (no prefix). Returns an (n, dim) L2-normalised array."""
    return _encode(texts)


def embed_query(question):
    """Embed a user question with the BGE retrieval prefix."""
    return _encode([QUERY_PREFIX + question])[0]


def chunk_to_text(chunk):
    """Prepend the section title so the embedding captures the topic."""
    return f"{chunk['title']}. {chunk['text']}"
