# Document-Grounded RAG Chatbot

A lightweight Retrieval-Augmented Generation (RAG) chatbot that ingests documents into a vector store and answers queries using a large language model.

## Why Mistral AI

I chose Mistral AI for this project for practical, test-focused reasons:

- Single API for both chat and embeddings, which keeps the pipeline simple.
- Experiment (free) tier is available for prototyping without upfront cost.
- Good latency for small to mid-size models, which fits an interactive chatbot.
- Clean vendor surface area: one provider, one key, fewer moving parts.
- Easy to swap later if you decide to move to a paid tier or a different provider.

## Setup

1. Create a `.env` file at the project root:

```
MISTRAL_API_KEY=your_key_here
```

2. Install dependencies:

```
pip install -e .
```

Optional: Use the frozen dependency lockfile:

```
pip install -r requirements-lock.txt
```

3. Put your documents under `data/` (supported: `.pdf`, `.txt`, `.md`, `.csv`).

## CLI Usage

Ingest documents into a FAISS vectorstore:

```
rag-chatbot ingest data
```

Ask a single question:

```
rag-chatbot chat --question "What is cancer ?"
```

Or start an interactive session:

```
rag-chatbot chat
```

## Streamlit UI

Run the UI locally:

```
streamlit run streamlit_app.py
```

Upload documents in the sidebar, build the vectorstore, then ask questions.

Chat features:
- History is displayed as `You:` / `Bot:` lines.
- Use **Reset Chat** in the sidebar to clear the conversation.

## Screenshots

![Chat UI](assets/demo1.png)
![Chat UI](assets/demo2.png)

## Notebook

Use the clean notebook here:

- `notebooks/document_rag_chatbot_mistral.ipynb`

## Notes

- The project is designed for English documents.
- The RAG pipeline is model-agnostic, so you can switch providers with minimal changes.

## Author

Swapnil S. Patil
