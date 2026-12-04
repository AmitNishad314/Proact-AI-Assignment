"""RAG: build a grounded prompt from retrieved chunks and ask Gemini."""
import os
import sys

from google import genai
from google.genai import types

from .config import LLM_MODEL, TOP_K
from .retrieval import Retriever

NOT_FOUND = "The PIB document does not contain this information."

SYSTEM_PROMPT = f"""You answer questions about India's health transformation \
using ONLY the numbered context excerpts taken from one PIB (Press Information \
Bureau) document.

Rules:
1. Use only facts stated in the context. Never add outside knowledge, and never guess numbers.
2. If the context does not contain the answer, reply exactly: "{NOT_FOUND}"
3. Keep the answer short and clear (2-5 sentences, or a few bullet points for lists).
4. After each fact, cite the excerpt it came from like [1] or [2]."""


def build_prompt(question, hits):
    context = "\n\n".join(
        f"[{n}] Section: {h['title']}\n{h['text']}" for n, h in enumerate(hits, 1)
    )
    return f"Context:\n{context}\n\nQuestion: {question}"


class RAGAssistant:
    def __init__(self):
        if not os.getenv("GEMINI_API_KEY"):
            raise RuntimeError("Set GEMINI_API_KEY first: export GEMINI_API_KEY=...")
        self.retriever = Retriever()
        self.client = genai.Client()  # reads GEMINI_API_KEY from the environment

    def ask(self, question, k=TOP_K):
        hits = self.retriever.search(question, k)
        response = self.client.models.generate_content(
            model=LLM_MODEL,
            contents=build_prompt(question, hits),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0,  # deterministic, less room for invention
                max_output_tokens=800,
            ),
        )
        return {"answer": (response.text or NOT_FOUND).strip(), "sources": hits}


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is AB-PMJAY?"
    result = RAGAssistant().ask(question)
    print(f"Q: {question}\n\nA: {result['answer']}\n\nSources used:")
    for n, h in enumerate(result["sources"], 1):
        print(f"  [{n}] chunk {h['id']} ({h['score']:.3f}) {h['title'][:70]}")
