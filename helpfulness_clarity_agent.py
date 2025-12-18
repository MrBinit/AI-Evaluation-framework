from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
import json, os, re

llm = ChatGroq(
    model=os.getenv("JUDGE_MODEL"),
    temperature=0.0,
    max_tokens=400,
)

SYSTEM_PROMPT = """
You evaluate answer quality for humans.

Judge:
1. Helpfulness (actionable, informative)
2. Clarity (structure, readability)

Return ONLY valid JSON.
"""

USER_TEMPLATE = """
Answer:
{answer}

Return JSON:

{{
  "helpfulness": {{
    "score": 0.0,
    "reason": ""
  }},
  "clarity": {{
    "score": 0.0,
    "reason": ""
  }}
}}
"""

def evaluate_helpfulness_clarity(answer: str) -> dict:
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=USER_TEMPLATE.format(answer=answer))
    ]
    response = llm.invoke(messages)
    match = re.search(r"\{.*\}", response.content, re.DOTALL)
    return json.loads(match.group()) if match else {}
