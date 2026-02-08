import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag_chatbot.config import RAGConfig
from rag_chatbot.vectorstore import build_vectorstore, load_vectorstore
from rag_chatbot.chatbot import DocumentChatbot

load_dotenv()

st.set_page_config(page_title="Document-Grounded RAG Chatbot", layout="wide")

st.title("Document-Grounded RAG Chatbot")

config = RAGConfig()

with st.sidebar:
    st.header("Configuration")
    st.write("Model:", config.chat_model)
    st.write("Embedding:", config.embedding_model)
    st.write("Top K:", config.top_k)
    st.write("Score Threshold:", config.score_threshold)

    st.divider()
    st.subheader("Ingest Documents")
    uploaded_files = st.file_uploader(
        "Upload files", type=["pdf", "txt", "md", "csv"], accept_multiple_files=True
    )
    ingest_clicked = st.button("Build Vectorstore")

if "vectorstore_ready" not in st.session_state:
    st.session_state.vectorstore_ready = False
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if ingest_clicked:
    if not uploaded_files:
        st.warning("Please upload at least one supported document.")
    else:
        with st.spinner("Building vectorstore..."):
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_dir_path = Path(tmp_dir)
                file_paths = []
                for f in uploaded_files:
                    target = tmp_dir_path / f.name
                    target.write_bytes(f.getbuffer())
                    file_paths.append(str(target))

                build_vectorstore(file_paths, config)
                st.session_state.vectorstore_ready = True
        st.success("Vectorstore built and saved.")

with st.sidebar:
    st.divider()
    reset_clicked = st.button("Reset Chat")
    if reset_clicked:
        st.session_state.chat_history = []

st.subheader("Chat")
if st.session_state.chat_history:
    for role, message in st.session_state.chat_history:
        label = "You" if role == "user" else "Bot"
        st.write(f"{label}: {message}")

with st.form("ask_form", clear_on_submit=True):
    question = st.text_input("You", placeholder="Ask something about your documents...")
    ask_clicked = st.form_submit_button("Ask")

if ask_clicked:
    if not st.session_state.vectorstore_ready:
        st.warning("Please build the vectorstore first.")
    elif not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Retrieving answer..."):
            vectorstore = load_vectorstore(config)
            bot = DocumentChatbot(vectorstore, config)
            answer = bot.ask(question.strip())
        st.session_state.chat_history.append(("user", question.strip()))
        st.session_state.chat_history.append(("assistant", answer))
        st.write(f"Bot: {answer}")
