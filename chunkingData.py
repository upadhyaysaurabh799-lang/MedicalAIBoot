# Load documents
import pickle
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from dataFixing import load_documents

# load api
load_dotenv()

# load documant(all pdf)
documents=load_documents()
# print("task 1 done!")



# Chunking
def get_chunks(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    chunks = text_splitter.split_documents(documents)
    return chunks


chunks=get_chunks(documents)
# print(f"Total Chunks: {len(chunks)}")
# print("\n chunks created successfully")
# print(chunks[0].page_content)

# print("task 3 done!")

with open("data/chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)

# print("✅ Chunks saved successfully to data/chunks.pkl")