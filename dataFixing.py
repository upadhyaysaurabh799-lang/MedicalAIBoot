from datasets import load_dataset
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader


# import dataset from huggingface
def load_huggingface_dataset():
    hugg_dataset = load_dataset("medalpaca/medical_meadow_medqa")
    train_data = hugg_dataset["train"]
    return train_data


from pathlib import Path

def create_pdf(train_data):

    DATA_PATH = Path(r"C:\Users\R&D\Desktop\MedicalAI\DATA\QNA")

    pdf_file = DATA_PATH / "dataset.pdf"

    doc = SimpleDocTemplate(str(pdf_file))
    styles = getSampleStyleSheet()
    content = []

    for i, row in enumerate(train_data):

        text = f"""
        Example {i+1}

        Input:
        {row['input']}

        Instruction:
        {row['instruction']}

        Output:
        {row['output']}
        """

        content.append(
            Paragraph(text.replace("\n", "<br/>"), styles["Normal"])
        )

        content.append(Spacer(1, 12))

    doc.build(content)

    

    return pdf_file

# load all pdf
def load_documents():

    DATA_PATH = Path(r"C:\Users\R&D\Desktop\MedicalAI\DATA")

    documents = []

    for pdf_file in DATA_PATH.rglob("*.pdf"):

     

        loader = PyPDFLoader(str(pdf_file))
        docs = loader.load()

        documents.extend(docs)

    

    return documents

documents=load_documents()


