from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


def get_api_key() -> str | None:
    return os.getenv("MISTRAL_API_KEY") or os.getenv("MISTRALAI_API_KEY")


def ensure_api_key_env() -> str:
    key = get_api_key()
    if not key:
        raise RuntimeError(
            "MISTRAL_API_KEY not found. Set it in your environment or .env file."
        )
    if not os.getenv("MISTRAL_API_KEY"):
        os.environ["MISTRAL_API_KEY"] = key
    if not os.getenv("MISTRALAI_API_KEY"):
        os.environ["MISTRALAI_API_KEY"] = key
    return key


@dataclass(frozen=True)
class RAGConfig:
    chat_model: str = os.getenv("MISTRAL_CHAT_MODEL", "mistral-small-latest")
    embedding_model: str = os.getenv("MISTRAL_EMBED_MODEL", "mistral-embed")
    chunk_size: int = int(os.getenv("RAG_CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "100"))
    top_k: int = int(os.getenv("RAG_TOP_K", "5"))
    score_threshold: float = float(os.getenv("RAG_SCORE_THRESHOLD", "0.4"))
    vectorstore_dir: str = os.getenv(
        "RAG_VECTORSTORE_DIR",
        str(Path("vectorestore") / "faiss_index"),
    )
    data_dir: str = os.getenv("RAG_DATA_DIR", "data")
