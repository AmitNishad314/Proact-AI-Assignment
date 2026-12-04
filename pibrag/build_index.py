"""Run the full indexing pipeline: ingest -> chunk -> embed -> save."""
import json
import numpy as np

from .config import DATA_DIR
from .ingestion import fetch_html, extract_blocks, cut_at_references
from .chunking import build_sections, make_chunks
from .embeddings import embed_documents, chunk_to_text


def main():
    DATA_DIR.mkdir(exist_ok=True)
    html = fetch_html()
    (DATA_DIR / "page.html").write_text(html, encoding="utf-8")

    blocks = cut_at_references(extract_blocks(html))
    sections = build_sections(blocks)
    chunks = make_chunks(sections)

    print(f"{len(blocks)} blocks -> {len(sections)} sections -> {len(chunks)} chunks\n")
    for c in chunks:
        print(f"[{c['id']:>2}] {c['words']:>3} words | {c['title'][:80]}")

    (DATA_DIR / "chunks.json").write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nEmbedding chunks (first run downloads the model, ~90 MB)...")
    emb = embed_documents([chunk_to_text(c) for c in chunks])
    np.save(DATA_DIR / "embeddings.npy", emb)
    print(f"Saved data/chunks.json and data/embeddings.npy (shape {emb.shape})")


if __name__ == "__main__":
    main()
