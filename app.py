"""Simple CLI interface for the On-Device Campus AI Assistant."""

import argparse
from rag_engine import CHAT_MODEL, EMBED_MODEL, LocalRAG


def print_result(result: dict) -> None:
    print("\n" + "=" * 70)
    print(f"ANSWER ({result['elapsed_sec']}s | model: {CHAT_MODEL}):")
    print(result["answer"])
    print("\nEXACT CITATIONS & PASSAGES USED:")
    for idx, cit in enumerate(result["citations"], 1):
        preview = cit["passage"].replace("\n", " ")
        if len(preview) > 320:
            preview = preview[:320] + "..."
        print(f"  [{idx}] Page {cit['page']} (score={cit['score']}): \"{preview}\"")
    print("=" * 70 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="On-Device Campus AI Assistant")
    parser.add_argument("--ask", type=str, help="Ask a single question and exit")
    parser.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="bm25")
    parser.add_argument("--chunk-size", type=int, default=700)
    args = parser.parse_args()

    print(f"Loading local RAG index (SLM={CHAT_MODEL}, Embed={EMBED_MODEL}, mode={args.mode})...")
    rag = LocalRAG(chunk_size=args.chunk_size, retrieval_mode=args.mode)
    print(f"Ready! Indexed {len(rag.chunks)} chunks from {rag.pdf_path.name}.")

    if args.ask:
        print_result(rag.ask(args.ask))
        return

    print("Type a question about the syllabus (or 'exit' to quit).\n")
    while True:
        try:
            q = input("Ask > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit", "q"}:
            break
        print_result(rag.ask(q))


if __name__ == "__main__":
    main()
