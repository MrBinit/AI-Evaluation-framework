from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
import json, os, re

llm = ChatGroq(
    model=os.getenv("JUDGE_MODEL"),
    temperature=0.0,
    max_tokens=400,
)

SYSTEM_PROMPT = """
You are an evaluation agent.

Tasks:
1. Score how relevant the answer is to the question.
2. Score how complete the answer is.

Return ONLY valid JSON.
"""

USER_TEMPLATE = """
Question:
{question}

Answer:
{answer}

Return JSON:

{{
  "relevance": {{
    "score": 0.0,
    "reason": ""
  }},
  "coverage": {{
    "score": 0.0,
    "reason": ""
  }}
}}
"""

def evaluate_relevance_coverage(question: str, answer: str) -> dict:
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=USER_TEMPLATE.format(
            question=question,
            answer=answer,
        ))
    ]
    response = llm.invoke(messages)
    match = re.search(r"\{.*\}", response.content, re.DOTALL)
    return json.loads(match.group()) if match else {}
