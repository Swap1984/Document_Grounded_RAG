from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from .config import RAGConfig
from .vectorstore import build_vectorstore, load_vectorstore
from .chatbot import DocumentChatbot


def _parse_args():
    parser = argparse.ArgumentParser(description="Document-grounded RAG chatbot")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Ingest documents into a FAISS vectorstore")
    ingest.add_argument(
        "paths",
        nargs="+",
        help="Files or directories to ingest (pdf, txt, md, csv)",
    )

    chat = sub.add_parser("chat", help="Ask questions against the vectorstore")
    chat.add_argument("--question", "-q", help="Question to ask")

    return parser.parse_args()


def _run_ingest(paths):
    config = RAGConfig()
    vectorstore = build_vectorstore(paths, config)
    print(f"Vectorstore saved to: {Path(config.vectorstore_dir).resolve()}")
    print(f"Chunks indexed: {vectorstore.index.ntotal}")


def _run_chat(question: str | None):
    config = RAGConfig()
    vectorstore = load_vectorstore(config)
    bot = DocumentChatbot(vectorstore, config)

    if question:
        answer = bot.ask(question)
        print(answer)
        return

    print("Enter a question (type 'exit' to quit)")
    while True:
        user_q = input("> ").strip()
        if not user_q or user_q.lower() in {"exit", "quit"}:
            break
        answer = bot.ask(user_q)
        print(answer)


def main():
    load_dotenv()
    args = _parse_args()

    if args.command == "ingest":
        _run_ingest(args.paths)
    elif args.command == "chat":
        _run_chat(args.question)


if __name__ == "__main__":
    main()
