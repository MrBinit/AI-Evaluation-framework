# from typing import List, Dict
# import json
# import os
# import re

# from langchain_core.documents import Document
# from langchain_core.messages import SystemMessage, HumanMessage
# from langchain_groq import ChatGroq


# # -------------------------------------------------
# # Judge LLM (LLaMA-4 Maverick)
# # -------------------------------------------------
# llm = ChatGroq(
#     model=os.getenv(
#         "MODEL_NAME",
#     ),
#     temperature=0.0,
#     max_tokens=900,
# )


# # -------------------------------------------------
# # SYSTEM PROMPT (LLaMA-4 Friendly)
# # -------------------------------------------------
# SYSTEM_PROMPT = """
# You are a factual evaluation agent.

# Your task is to evaluate whether the chatbot answer contains hallucinated
# or unsupported factual claims based on the provided context.

# You must ALWAYS return a JSON object.
# If you are unsure, return an empty evaluation with zero scores.

# Do not explain your reasoning outside the JSON.
# """


# # -------------------------------------------------
# # USER PROMPT (WITH JSON FRAME)
# # -------------------------------------------------
# USER_TEMPLATE = """
# Question:
# {question}

# Chatbot Answer:
# {answer}

# Retrieved Context:
# {context}

# Evaluate the answer by extracting factual claims and verifying them
# against the retrieved context.

# You must return JSON between the markers BEGIN_JSON and END_JSON.

# BEGIN_JSON
# {{
#   "claims": [
#     {{
#       "claim": "",
#       "verdict": "Supported | Partially Supported | Unsupported | Contradicted",
#       "evidence": null
#     }}
#   ],
#   "summary": {{
#     "total_claims": 0,
#     "supported": 0,
#     "unsupported": 0,
#     "contradicted": 0,
#     "hallucination_score": 0.0
#   }}
# }}
# END_JSON
# """


# # -------------------------------------------------
# # SAFE JSON PARSER (LLaMA-4 AWARE)
# # -------------------------------------------------
# def _safe_json_parse(text: str) -> Dict:
#     if not text or not text.strip():
#         return {}

#     # Prefer framed JSON
#     framed = re.search(
#         r"BEGIN_JSON\s*(\{.*?\})\s*END_JSON",
#         text,
#         re.DOTALL,
#     )
#     if framed:
#         try:
#             return json.loads(framed.group(1))
#         except json.JSONDecodeError:
#             pass

#     # Fallback: first JSON object found
#     fallback = re.search(r"\{.*\}", text, re.DOTALL)
#     if fallback:
#         try:
#             return json.loads(fallback.group())
#         except json.JSONDecodeError:
#             return {}

#     return {}


# # -------------------------------------------------
# # MAIN JUDGE FUNCTION
# # -------------------------------------------------
# def judge_answer(
#     question: str,
#     answer: str,
#     retriever,
#     k: int = 5,
# ) -> Dict:
#     """
#     Evaluates hallucination / faithfulness of an answer.
#     Safe against empty or malformed LLM output.
#     """

#     # -------------------------------------------------
#     # Retrieve fresh evidence from vector DB
#     # -------------------------------------------------
#     try:
#         docs: List[Document] = retriever.invoke(question)
#         context = "\n\n".join(d.page_content for d in docs[:k])
#     except Exception:
#         context = ""

#     messages = [
#         SystemMessage(content=SYSTEM_PROMPT),
#         HumanMessage(
#             content=USER_TEMPLATE.format(
#                 question=question,
#                 answer=answer,
#                 context=context,
#             )
#         ),
#     ]

#     # -------------------------------------------------
#     # First attempt
#     # -------------------------------------------------
#     response = llm.invoke(messages)
#     parsed = _safe_json_parse(response.content)

#     # -------------------------------------------------
#     # Retry ONCE if invalid (very important for LLaMA-4)
#     # -------------------------------------------------
#     if not parsed:
#         messages.append(
#             HumanMessage(
#                 content="Return the evaluation JSON now. No explanation."
#             )
#         )
#         response = llm.invoke(messages)
#         parsed = _safe_json_parse(response.content)

#     # -------------------------------------------------
#     # HARD FALLBACK (never crash the app)
#     # -------------------------------------------------
#     if not parsed:
#         return {
#             "claims": [],
#             "summary": {
#                 "total_claims": 0,
#                 "supported": 0,
#                 "unsupported": 0,
#                 "contradicted": 0,
#                 "hallucination_score": 1.0,
#             },
#             "error": "Judge model returned empty or invalid JSON",
#             "raw_output": response.content,
#         }

#     return parsed


from typing import List, Dict
import json
import re
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document

# -------------------------------------------------
# Load ENV
# -------------------------------------------------
load_dotenv()
assert os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY not found"

# -------------------------------------------------
# OpenAI Judge Model (STRICT + RELIABLE)
# -------------------------------------------------
llm = ChatOpenAI(
    model="gpt-4o",
    temperature=0.0,
    max_tokens=900,
)

# -------------------------------------------------
# Prompts
# -------------------------------------------------
SYSTEM_PROMPT = """
You are a strict factual evaluation agent.

Your task is to evaluate whether the chatbot answer is supported
by the retrieved context.

Rules:
- Return ONLY valid JSON
- No markdown
- No explanations outside JSON
- No trailing text

If you cannot evaluate, return an empty JSON object {}.
"""

USER_TEMPLATE = """
Question:
{question}

Chatbot Answer:
{answer}

Retrieved Context:
{context}

Return ONLY valid JSON in this EXACT format:

{{
  "claims": [
    {{
      "claim": "...",
      "verdict": "Supported | Partially Supported | Unsupported | Contradicted",
      "evidence": "quoted text or null"
    }}
  ],
  "summary": {{
    "total_claims": 0,
    "supported": 0,
    "unsupported": 0,
    "contradicted": 0,
    "hallucination_score": 0.0
  }}
}}
"""

# -------------------------------------------------
# Safe JSON extraction
# -------------------------------------------------
def _safe_json_parse(text: str) -> Dict:
    if not text or not text.strip():
        return {}

    # Remove markdown if any
    text = re.sub(r"```json|```", "", text).strip()

    # Extract first JSON object
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}

    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return {}

# -------------------------------------------------
# Judge Function
# -------------------------------------------------
def judge_answer(
    question: str,
    answer: str,
    retriever,
    k: int = 3,  # KEEP SMALL FOR STABILITY
) -> Dict:
    # Re-retrieve evidence from vector DB
    docs: List[Document] = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs[:k])

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=USER_TEMPLATE.format(
                question=question,
                answer=answer,
                context=context,
            )
        ),
    ]

    response = llm.invoke(messages)
    parsed = _safe_json_parse(response.content)

    # Hard fallback (never crash UI)
    if not parsed:
        return {
            "claims": [],
            "summary": {
                "total_claims": 0,
                "supported": 0,
                "unsupported": 0,
                "contradicted": 0,
                "hallucination_score": 1.0,
            },
            "error": "Judge model returned empty or invalid JSON",
            "raw_output": response.content,
        }

    return parsed
