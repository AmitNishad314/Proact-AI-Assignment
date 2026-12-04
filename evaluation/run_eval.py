"""Evaluate retrieval (hit@k) and, optionally, refusal behaviour.

    python -m evaluation.run_eval              # retrieval only (fast, no API calls)
    python -m evaluation.run_eval --generate   # also run the LLM and save answers
"""
import json
import sys
import time
from pathlib import Path

from pibrag.retrieval import Retriever

HERE = Path(__file__).parent
K = 4


def norm(s):
    return " ".join(s.lower().split())


def main(generate=False):
    questions = json.loads((HERE / "questions.json").read_text())
    retriever = Retriever()
    answerable = [x for x in questions if x["keyword"]]
    hit1 = hitk = 0

    print(f"{'Rank':<6}Question")
    for item in answerable:
        hits = retriever.search(item["q"], K)
        rank = next((i + 1 for i, h in enumerate(hits)
                     if norm(item["keyword"]) in norm(h["text"])), None)
        hit1 += rank == 1
        hitk += rank is not None
        print(f"{str(rank or 'MISS'):<6}{item['q']}")

    n = len(answerable)
    print(f"\nRetrieval over {n} answerable questions:")
    print(f"  hit@1 = {hit1}/{n} ({hit1 / n:.0%})")
    print(f"  hit@{K} = {hitk}/{n} ({hitk / n:.0%})")

    if generate:
        from pibrag.generation import RAGAssistant, NOT_FOUND
        bot = RAGAssistant()
        lines, refused_ok = [], 0
        refusals = [x for x in questions if not x["keyword"]]
        for item in questions:
            ans = bot.ask(item["q"])["answer"]
            if not item["keyword"]:
                refused_ok += NOT_FOUND in ans
            lines.append(f"### {item['q']}\n\n{ans}\n")
            time.sleep(5)  # stay inside free-tier rate limits
        (HERE / "results.md").write_text("\n".join(lines), encoding="utf-8")
        print(f"\nRefusals correct: {refused_ok}/{len(refusals)}")
        print("Answers saved to evaluation/results.md")


if __name__ == "__main__":
    main(generate="--generate" in sys.argv)
