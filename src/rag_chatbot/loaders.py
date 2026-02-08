from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

from langchain_community.document_loaders import CSVLoader, PyPDFLoader, TextLoader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv"}


def _iter_files(inputs: Iterable[str]) -> List[Path]:
    files: list[Path] = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            for ext in SUPPORTED_EXTENSIONS:
                files.extend(path.rglob(f"*{ext}"))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"Path not found: {path}")
    return sorted(set(files))


def load_documents(inputs: Iterable[str]):
    files = _iter_files(inputs)
    if not files:
        raise ValueError("No supported documents found.")

    documents = []
    for file_path in files:
        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            continue

        if ext == ".pdf":
            loader = PyPDFLoader(str(file_path))
        elif ext == ".csv":
            loader = CSVLoader(str(file_path))
        else:
            loader = TextLoader(str(file_path), encoding="utf-8")

        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = file_path.name
        documents.extend(docs)

    if not documents:
        raise ValueError("No documents were loaded.")
    return documents
