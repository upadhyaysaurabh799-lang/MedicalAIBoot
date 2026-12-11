
import os
import pickle

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

load_dotenv()

# ---------------------------------
# 1. Initialize LLM
# ---------------------------------

import streamlit as st
import os

groq_api_key = st.secrets.get(
    "groq_api",
    os.getenv("groq_api") or os.getenv("GROQ_API_KEY")
)

if not groq_api_key:
    raise ValueError("Groq API key is missing. Configure it in Streamlit Secrets.")

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    api_key=groq_api_key
)

# ---------------------------------
# 2. Load existing chunks
# ---------------------------------

with open("data/chunks.pkl", "rb") as f:
    loaded_chunks = pickle.load(f)

# ---------------------------------
# 3. Load Embeddings model
# ---------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# ---------------------------------
# 4. Load EXISTING FAISS index
# ---------------------------------

vectorstore = FAISS.load_local(
    "data/faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

print("FAISS index loaded successfully!")

# ---------------------------------
# 5. Create BM25 Retriever
# ---------------------------------

bm25_retriever = BM25Retriever.from_documents(
    loaded_chunks
)

bm25_retriever.k = 5

# ---------------------------------
# 6. Create FAISS Retriever
# ---------------------------------

faiss_retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}
)

# ---------------------------------
# 7. Create Hybrid Retriever
# ---------------------------------

hybrid_retriever = EnsembleRetriever(
    retrievers=[
        bm25_retriever,
        faiss_retriever
    ],
    weights=[0.5, 0.5]
)

print("Hybrid Retriever ready!")

# ---------------------------------
# 8. Reusable functions
# ---------------------------------

def get_hybrid_retriever():
    return hybrid_retriever


def get_embeddings():
    return embeddings


def get_vectorstore():
    return vectorstore
