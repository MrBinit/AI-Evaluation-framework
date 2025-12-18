from retriever_setup import hybrid_retriever
from rag_answer import rag_answer

answer = rag_answer(
    question="What is the history of Baneshwor?",
    retriever=hybrid_retriever,
)

print(answer)
