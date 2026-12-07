
from typing import TypedDict
from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from EmbaddingRetrivecldb import get_hybrid_retriever,llm




# Initialize retriever only once

retriever = get_hybrid_retriever()

load_dotenv()



#   Graph State



class AgentState(TypedDict):
    question: str
    documents: list
    generation: str
    retry_count: int
    is_relevant: bool


# ---------------------------------
# 7. Retrieval Node
# ---------------------------------

def retrieve(state: AgentState):

    print("\n[Agent] Retrieving documents...")

    documents = retriever.invoke(
        state["question"]
    )

    return {
        "documents": documents
    }


# ---------------------------------
# 8. Document Grading Node
# ---------------------------------

def grade_documents(state: AgentState):

    print("\n[Agent] Checking document relevance...")

    context = "\n\n".join(
        doc.page_content
        for doc in state["documents"]
    )

    prompt = f"""
    You are a document relevance evaluator.

    User Question:
    {state['question']}

    Retrieved Documents:
    {context}

    Are these documents relevant to answering
    the user's question?

    Reply with only:
    YES or NO
    """

    response = llm.invoke(prompt)

    result = response.content.strip().upper()

    relevant = result.startswith("YES")

    print("[Agent] Relevant:", relevant)

    return {
        "is_relevant": relevant
    }


# ---------------------------------
# 9. Query Rewrite Node
# ---------------------------------

def rewrite_query(state: AgentState):

    print("\n[Agent] Rewriting search query...")

    prompt = f"""
    Rewrite the following question to improve
    document retrieval.

    Original Question:
    {state['question']}

    Return only the improved search query.
    """

    response = llm.invoke(prompt)

    new_question = response.content.strip()

    print("[Agent] New Query:", new_question)

    return {
        "question": new_question,
        "retry_count": state["retry_count"] + 1
    }


# ---------------------------------
# 10. Generate Answer Node
# ---------------------------------

def generate_answer(state: AgentState):

    print("\n[Agent] Generating answer...")

    context = "\n\n".join(
        doc.page_content
        for doc in state["documents"]
    )

    if not state["is_relevant"]:
        return {
            "generation": (
                "I could not find sufficiently relevant "
                "information in the available documents. "
                "Please consult a qualified healthcare professional "
                "for medical advice."
            )
        }

    prompt = f"""
    You are a helpful medical information assistant.

    Answer the user's question using the context below.

    Context:
    {context}

    Question:
    {state['question']}

    Instructions:
    - Give clear and simple answers.
    - Do not invent medical facts.
    - If information is missing, say so.
    - Do not provide a diagnosis.

    Answer:
    """

    response = llm.invoke(prompt)

    return {
        "generation": response.content
    }


# ---------------------------------
# 11. Conditional Routing
# ---------------------------------

def decide_next_step(state: AgentState):

    if state["is_relevant"]:
        return "generate"

    if state["retry_count"] < 1:
        return "rewrite"

    return "generate"


# ---------------------------------
# 12. Build LangGraph
# ---------------------------------

workflow = StateGraph(AgentState)

workflow.add_node("retrieve", retrieve)
workflow.add_node("grade", grade_documents)
workflow.add_node("rewrite", rewrite_query)
workflow.add_node("generate", generate_answer)
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade")
workflow.add_conditional_edges(
    "grade",
    decide_next_step,
    {
        "generate": "generate",
        "rewrite": "rewrite"
    }
)
workflow.add_edge("rewrite", "retrieve")
workflow.add_edge("generate", END)
   

agentic_rag = workflow.compile()

