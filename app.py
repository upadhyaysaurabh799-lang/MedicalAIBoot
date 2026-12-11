
import streamlit as st
import pymupdf
import pytesseract

from PIL import Image
from io import BytesIO

from LLMconnect import workflow, llm
from guardrails.guardrails import (
    validate_input,
    check_medical_scope,
    validate_output
)

agentic_rag = workflow.compile()
# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="MedicalAI | Health Assistant",
    page_icon="🩺",
    layout="wide"
)


# --------------------------------
# CUSTOM UI
# --------------------------------

st.markdown("""
<style>


.stApp {
    background: #0b1120;
    color: #ffffff !important;
}

/* Main headings */
.main-title {
    font-size: 40px;
    font-weight: 900;
    color: #ffffff !important;
    margin-bottom: 8px;
}

/* Normal text */
.stApp p,
.stApp label,
.stApp span,
.stApp li {
    color: #f1f5f9;
    font-weight: 500;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #111c30;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: #17263c;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 16px;
}

[data-testid="stChatMessage"] p {
    color: #ffffff !important;
    font-size: 16px;
    line-height: 1.8;
    font-weight: 500;
}

/* Input field */
.stChatInput textarea {
    color: #ffffff !important;
    font-size: 16px !important;
}

/* Info card */
.info-card {
    background: #17263c;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #334155;
    color: #ffffff !important;
    font-size: 16px;
    font-weight: 600;
}

/* Buttons */
.stButton > button {
    background: #0f766e;
    color: #ffffff !important;
    font-weight: 700;
    border: 1px solid #2dd4bf;
    border-radius: 10px;
}

/* Uploaded file and captions */
.stCaption, [data-testid="stCaptionContainer"] {
    color: #cbd5e1 !important;
    font-weight: 500;
}


</style>
""", unsafe_allow_html=True)


# --------------------------------
# SESSION STATE
# --------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "report_context" not in st.session_state:
    st.session_state.report_context = ""

if "report_signature" not in st.session_state:
    st.session_state.report_signature = None


# --------------------------------
# REPORT TEXT EXTRACTION
# --------------------------------

def extract_image_text(image):

    image = Image.open(image).convert("RGB")

    text = pytesseract.image_to_string(
        image,
        lang="eng+hin"
    )

    return text


def extract_pdf_text(pdf_bytes):

    document = pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    extracted_text = []

    for page_number, page in enumerate(document):

        text = page.get_text().strip()

        # OCR fallback for scanned pages
        if not text:

            pix = page.get_pixmap(
                matrix=pymupdf.Matrix(2, 2),
                alpha=False
            )

            image = Image.frombytes(
                "RGB",
                [pix.width, pix.height],
                pix.samples
            )

            text = pytesseract.image_to_string(
                image,
                lang="eng"
            )

        extracted_text.append(
            f"Page {page_number + 1}:\n{text}"
        )

    document.close()

    return "\n\n".join(extracted_text)


def process_report(uploaded_file):

    file_bytes = uploaded_file.getvalue()

    if uploaded_file.type == "application/pdf":

        return extract_pdf_text(file_bytes)

    elif uploaded_file.type in [
        "image/png",
        "image/jpeg"
    ]:

        return extract_image_text(
            BytesIO(file_bytes)
        )

    return ""


# --------------------------------
# SIDEBAR
# --------------------------------

with st.sidebar:

    st.markdown("## 🩺 MedicalAI")

    st.caption("Your AI-powered medical information assistant")

    st.divider()

    st.markdown("### 📄 Upload Medical Report")

    uploaded_file = st.file_uploader(
        "Upload PDF or image",
        type=["pdf", "png", "jpg", "jpeg"],
        help="Upload a medical report for AI-assisted explanation."
    )

    if uploaded_file:

        signature = (
            uploaded_file.name,
            uploaded_file.size
        )

        if signature != st.session_state.report_signature:

            with st.spinner("Reading your medical report..."):

                try:

                    report_text = process_report(
                        uploaded_file
                    )

                    st.session_state.report_context = report_text
                    st.session_state.report_signature = signature

                    if report_text.strip():

                        st.success("Report processed successfully!")

                    else:

                        st.warning("No readable text found in this report.")

                except Exception as e:

                    st.error(f"Report processing failed: {e}")

                    st.session_state.report_context = ""
                    st.session_state.report_signature = None

        if st.session_state.report_context:

            st.info(
                f"Loaded: {uploaded_file.name}"
            )

            with st.expander("View extracted report text"):

                st.text(
                    st.session_state.report_context[:10000]
                )

    else:

        st.session_state.report_context = ""
        st.session_state.report_signature = None

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.messages = []
        st.rerun()

    st.markdown("### ⚕️ Medical Disclaimer")

    st.caption(
        "MedicalAI provides educational information only. "
        "It does not replace a qualified healthcare professional."
    )


# --------------------------------
# MAIN INTERFACE
# --------------------------------

st.markdown(
    '<div class="main-title">MedicalAI Assistant 🩺</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Understand your health reports and ask medical questions.</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="info-card">'
    '👋 Welcome! Ask a medical question or upload your medical report '
    'to understand its contents.'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------
# CHAT HISTORY
# --------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# --------------------------------
# CHAT INPUT
# --------------------------------

question = st.chat_input(
    "Ask your medical question..."
)


# --------------------------------
# PROCESS USER QUESTION
# --------------------------------

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("MedicalAI is thinking..."):

            try:

                # Input guardrail
                valid, message = validate_input(question)

                if not valid:

                    answer = message

                else:

                    # Medical scope check
                    is_medical, message = check_medical_scope(
                        question,
                        llm
                    )

                    if not is_medical:

                        answer = message

                    else:

                        # Run Agentic RAG
                        result = agentic_rag.invoke({

                            "question": question,

                            "original_question": question,

                            "report_context":
                                st.session_state.report_context,

                            "documents": [],

                            "generation": "",

                            "retry_count": 0,

                            "is_relevant": False

                        })

                        # Output validation
                        valid_output, answer = validate_output(
                            result["generation"]
                        )

                        if not valid_output:
                            answer = answer

                st.markdown(answer)

            except Exception as e:

                answer = (
                    "Something went wrong while generating "
                    "your answer. Please try again."
                )

                st.error(str(e))

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
