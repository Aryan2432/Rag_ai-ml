import streamlit as st
import chromadb
import ollama
from chromadb.utils.embedding_functions.ollama_embedding_function import (
    OllamaEmbeddingFunction,
)
from sentence_transformers import CrossEncoder

# ---------- CONFIG ----------
CHROMA_PATH = "./demo-rag-chroma"
COLLECTION_NAME = "rag_app"
EMBEDDING_MODEL = "nomic-embed-text:latest"
LLM_MODEL = "llama3.2:3b"

# ---------- SYSTEM PROMPT ----------
system_prompt = """
You are an AI assistant tasked with providing detailed answers based solely on the given context...
"""

# ---------- FUNCTIONS ----------
def get_vector_collection():
    try:
        ollama_ef = OllamaEmbeddingFunction(
            url="http://localhost:11434/api/embeddings",
            model_name=EMBEDDING_MODEL,
        )
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        return client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=ollama_ef,
            metadata={"hnsw:space": "cosine"},
        )
    except Exception as e:
        st.error(f"Error initializing vectorstore: {e}")
        return None

def query_collection(prompt: str, n_results: int = 10):
    collection = get_vector_collection()
    if collection is None:
        return {}
    try:
        return collection.query(query_texts=[prompt], n_results=n_results)
    except Exception as e:
        st.error(f"Error querying collection: {e}")
        return {}

def re_rank_cross_encoders(documents: list[str], prompt: str):
    if not documents:
        return "", []
    try:
        encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        ranks = encoder.rank(prompt, documents, top_k=3)
        top_chunks = [documents[r["corpus_id"]] for r in ranks]
        top_ids = [r["corpus_id"] for r in ranks]
        return "\n".join(top_chunks), top_ids
    except Exception as e:
        st.error(f"Error during reranking: {e}")
        return "", []

def call_llm(context: str, prompt: str):
    try:
        response = ollama.chat(
            model=LLM_MODEL,
            stream=True,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context: {context}\nQuestion: {prompt}"},
            ],
        )
        for chunk in response:
            if not chunk["done"]:
                yield chunk["message"]["content"]
            else:
                break
    except Exception as e:
        st.error(f"Error from LLM: {e}")
        yield "⚠️ Failed to generate a response."

# ---------- UI ----------
st.set_page_config(page_title="Ask Questions from Documents")
st.title("🧠 Ask Questions from Processed PDFs")

st.markdown("""
Use this interface to ask questions from already uploaded and indexed documents.

""")

# ---------- MAIN ----------
prompt = st.text_area("🔍 Enter your question below:", key="user_input", height=100)

if st.button("🚀 Submit", use_container_width=True):
    if not prompt.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("🔍 Searching..."):
            results = query_collection(prompt)
            docs = results.get("documents", [[]])[0]

            if not docs:
                st.error("No relevant documents found in the database.")
            else:
                context, top_ids = re_rank_cross_encoders(docs, prompt)

                if context:
                    st.markdown("### 🧾 Answer:")
                    st.write_stream(call_llm(context, prompt))

                    with st.expander("📄 Retrieved Chunks"):
                        st.write(context)

                    with st.expander("📌 Relevant Chunk Indices"):
                        st.write(top_ids)
                else:
                    st.warning("Could not identify relevant chunks after reranking.")
