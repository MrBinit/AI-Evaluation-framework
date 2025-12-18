from typing import List
from langchain_core.documents import Document

from llm_answer import call_llm  # your existing LLM function


def rag_answer(
    question: str,
    retriever,
    k: int = 3,
) -> str:
    """
    Connects retriever -> context -> LLM
    """

    # 1. Retrieve documents
    docs: List[Document] = retriever.invoke(question)

    if not docs:
        return "I don't know based on the provided information."

    # 2. Build context
    context = "\n\n".join(doc.page_content for doc in docs[:k])

    # 3. Call LLM
    return call_llm(
        question=question,
        context=context,
    )
