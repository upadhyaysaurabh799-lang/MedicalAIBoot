from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from EmbaddingRetrivecldb import hybrid_retriever

load_dotenv()

# LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
   
)

# Prompt
prompt = ChatPromptTemplate.from_template("""
You are an expert medical AI assistant.

Use ONLY the provided context to answer.

If the answer is not found in the context, reply:
"I don't know based on the provided documents."

Context:
{context}

Question:
{question}

Return the answer in the following format:

Answer:
<main answer>

Summary:
<2-3 line summary>

Confidence:
High / Medium / Low

Source:
<Mention which retrieved document or page if available>
""")

def ask_question(question: str):

    docs = hybrid_retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    chain = prompt | llm

    response = chain.invoke({
        "context": context,
        "question": question
    })

    return response.content


query = "What is Hemoglobin?"

answer = ask_question(query)

print(answer)