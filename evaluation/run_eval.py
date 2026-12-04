"""Evaluate retrieval (dense-only vs hybrid) and refusal behaviour.

    python -m evaluation.run_eval              # retrieval only (no API calls)
    python -m evaluation.run_eval --generate   # also run the LLM, save answers
"""
import json
import sys
import time
from pathlib import Path

from pibrag.retrieval import Retriever

HERE = Path(__file__).parent


def norm(s):
    s = s.lower().replace("–", "-").replace("—", "-")
    return " ".join(s.split())


def evaluate(retriever, answerable, hybrid, k, verbose):
    hit1 = hitk = 0
    for item in answerable:
        hits = retriever.search(item["q"], k, hybrid=hybrid)
        rank = next((i + 1 for i, h in enumerate(hits)
                     if norm(item["keyword"]) in norm(h["text"])), None)
        hit1 += rank == 1
        hitk += rank is not None
        if verbose:
            if rank:
                print(f"  {rank:<5}{item['q']}")
            else:
                holders = [c["id"] for c in retriever.chunks
                           if norm(item["keyword"]) in norm(c["text"])]
                why = (f"keyword is in chunk(s) {holders} but not retrieved"
                       if holders else "keyword is in NO chunk -> check ingestion/keyword")
                print(f"  MISS {item['q']}\n       ({why})")
    return hit1, hitk


def main(generate=False):
    questions = json.loads((HERE / "questions.json").read_text())
    retriever = Retriever()
    answerable = [x for x in questions if x["keyword"]]
    n = len(answerable)

    for name, hybrid in (("DENSE ONLY (required pipeline)", False),
                         ("HYBRID (optional extra)", True)):
        for k in (4, 6):
            print(f"\n== {name}, top-{k} ==")
            h1, hk = evaluate(retriever, answerable, hybrid, k, verbose=(k == 6))
            print(f"  hit@1 = {h1}/{n} ({h1 / n:.0%})   hit@{k} = {hk}/{n} ({hk / n:.0%})")

    if generate:
        from pibrag.generation import RAGAssistant, NOT_FOUND
        bot = RAGAssistant()
        lines, ok = [], 0
        refusals = [x for x in questions if not x["keyword"]]
        for item in questions:
            ans = bot.ask(item["q"])["answer"]
            if not item["keyword"]:
                ok += NOT_FOUND in ans
            lines.append(f"### {item['q']}\n\n{ans}\n")
            time.sleep(5)  # stay inside free-tier rate limits
        (HERE / "results.md").write_text("\n".join(lines), encoding="utf-8")
        print(f"\nRefusals correct: {ok}/{len(refusals)}")
        print("Answers saved to evaluation/results.md")


if __name__ == "__main__":
    main(generate="--generate" in sys.argv)
