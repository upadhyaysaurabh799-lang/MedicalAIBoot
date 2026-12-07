from datasets import load_dataset
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader



# load all pdf
def load_documents():

    DATA_PATH = Path(r"C:\Users\Administrator\Desktop\SaurabhUpadhyay\MedicalAIBoot\all data")

    documents = []

    for pdf_file in DATA_PATH.rglob("*.pdf"):

     

        loader = PyPDFLoader(str(pdf_file))
        docs = loader.load()

        documents.extend(docs)

    

    return documents

documents=load_documents()


