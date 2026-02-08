from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings

from .config import RAGConfig, ensure_api_key_env
from .loaders import load_documents


def _split_documents(documents, config: RAGConfig):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(documents)


def build_vectorstore(inputs, config: RAGConfig) -> FAISS:
    ensure_api_key_env()
    documents = load_documents(inputs)
    splits = _split_documents(documents, config)
    if not splits:
        raise ValueError("No document chunks were created.")

    embeddings = MistralAIEmbeddings(model=config.embedding_model)
    vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)

    persist_path = Path(config.vectorstore_dir)
    persist_path.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(persist_path))
    return vectorstore


def load_vectorstore(config: RAGConfig) -> FAISS:
    ensure_api_key_env()
    persist_path = Path(config.vectorstore_dir)
    if not persist_path.exists():
        raise FileNotFoundError(
            f"Vectorstore not found at {persist_path}. Run ingest first."
        )
    embeddings = MistralAIEmbeddings(model=config.embedding_model)
    return FAISS.load_local(
        str(persist_path),
        embeddings,
        allow_dangerous_deserialization=True,
    )
