"""Terminal interface for the PIB RAG assistant."""
from pibrag.generation import RAGAssistant


def main():
    assistant = RAGAssistant()
    print("India's Health Transformation Q&A (answers come only from the PIB document)")
    print("Type a question, or press Enter on an empty line to quit.\n")
    while True:
        question = input("Question> ").strip()
        if not question:
            break
        result = assistant.ask(question)
        print(f"\nAnswer:\n{result['answer']}\n")
        print("Sources used:")
        for n, h in enumerate(result["sources"], 1):
            snippet = h["text"][:90].replace("\n", " ")
            print(f"  [{n}] {h['title'][:60]} (similarity {h['score']:.2f})")
            print(f"      {snippet}...")
        print()


if __name__ == "__main__":
    main()
