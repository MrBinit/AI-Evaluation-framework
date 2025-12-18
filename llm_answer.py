import os
from pathlib import Path
import yaml
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage


# Load env
load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("GROQ_API_KEY not found in environment")

MODEL_NAME = os.getenv("MODEL_NAME", "openai/gpt-oss-20b")

# Load system prompt from YAML
PROMPT_PATH = Path(
    "/Users/mrbinit/Desktop/agents-as-evaluator/prompts/system_prompt.yaml"
)

with open(PROMPT_PATH, "r", encoding="utf-8") as f:
    prompt_config = yaml.safe_load(f)

SYSTEM_PROMPT = prompt_config["system_prompt"]
USER_TEMPLATE = prompt_config["user_template"]

# Initialize LLM
llm = ChatGroq(
    model=MODEL_NAME,
    temperature=0.3,
    max_tokens=512,
)

# LLM call function
def call_llm(question: str, context: str) -> str:
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=USER_TEMPLATE.format(
                question=question,
                context=context,
            )
        ),
    ]

    response = llm.invoke(messages)
    return response.content
