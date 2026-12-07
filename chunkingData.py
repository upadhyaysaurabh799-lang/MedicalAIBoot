# Load documents
import pickle
from dotenv import load_dotenv
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dataFixing import load_documents

# load api
load_dotenv()

# load documant(all pdf)
documents=load_documents()
# print("task 1 done!")



#  Chunking
def get_chunks(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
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


chunks = get_chunks(documents)

print(f"Total Chunks: {len(chunks)}")
print("\nChunks created successfully")
print("Task 3 done!")

#import os
import pickle

# Create data folder
os.makedirs("data", exist_ok=True)

# Save chunks
with open("data/chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)

print("Chunks saved successfully!")