import pickle
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
import pandas as pd
from dataFixing import load_documents
from langchain_community.vectorstores import FAISS

load_dotenv()



# load chunk
with open("data/chunks.pkl", "rb") as f:
    loaded_chunks = pickle.load(f)


 # Embedding
def get_embedding():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

# Function CALL
embeddings = get_embedding()


# vector store
vectorstore=FAISS.from_documents(loaded_chunks,embeddings)
# save vector store
vectorstore.save_local("data/faiss_index")



#hybrid  retriver
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

# BM25 Retriever
bm25_retriever = BM25Retriever.from_documents(loaded_chunks)
bm25_retriever.k = 5

# FAISS Retriever
faiss_retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)

# Hybrid Retriever
hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, faiss_retriever],
    weights=[0.5, 0.5]
)


