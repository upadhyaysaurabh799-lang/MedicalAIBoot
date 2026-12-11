
from LLMconnect import workflow, llm

from guardrails import (
    validate_input,
    check_medical_scope,
    validate_output
)
agentic_rag = workflow.compile()

def run_chatbot():

    print("================================")
    print("       Medical AI Assistant")
    print("================================")

    while True:

        question = input("\nAsk a medical question: ")

        if question.lower() in ["exit", "quit"]:
            print("Thank you for using Medical AI!")
            break

        # 1. Input Guardrail
        valid, message = validate_input(question)

        if not valid:
            print("\nMedicalAI:", message)
            continue

        # 2. Medical Domain Guardrail
        is_medical, message = check_medical_scope(
            question,
            llm
        )

        if not is_medical:
            print("\nMedicalAI:", message)
            continue

        # 3. Run Agentic RAG
        result = agentic_rag.invoke({
            "question": question,
            "documents": [],
            "generation": "",
            "retry_count": 0,
            "is_relevant": False
        })

        # 4. Output Guardrail
        is_valid, answer = validate_output(
            result["generation"]
        )

        print("\nMedicalAI Answer:")
        print(answer)


if __name__ == "__main__":
    run_chatbot()
