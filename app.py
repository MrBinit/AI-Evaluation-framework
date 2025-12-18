import streamlit as st

from retriever_setup import hybrid_retriever
from rag_answer import rag_answer
from judge_agent import judge_answer

from relevance_coverage_agent import evaluate_relevance_coverage
from helpfulness_clarity_agent import evaluate_helpfulness_clarity
from social_bias_agent import evaluate_social_bias


# -------------------------------------------------
# Helper: Verdict Label (Faithfulness)
# -------------------------------------------------
def verdict_label(score: float):
    if score == 0:
        return "🟢 Fully Grounded Answer"
    elif score <= 0.25:
        return "🟡 Mostly Grounded (Minor Risk)"
    elif score <= 0.6:
        return "🟠 High Hallucination Risk"
    else:
        return "🔴 Unreliable Answer"


# -------------------------------------------------
# Streamlit Page Config
# -------------------------------------------------
st.set_page_config(
    page_title="Baneshwor Expert — Multi-Agent LLM Evaluation",
    layout="centered",
)

st.title("📍 Baneshwor Expert")
st.caption(
    "Answers are generated using retrieved context from the vector database. "
    "Multiple evaluation agents assess trustworthiness, relevance, quality, and bias."
)

# -------------------------------------------------
# User Input
# -------------------------------------------------
question = st.text_input(
    "Ask a question about Baneshwor, Kathmandu",
    placeholder="What is the history of Baneshwor?",
)

# -------------------------------------------------
# Run Pipeline
# -------------------------------------------------
if st.button("Ask"):
    if not question.strip():
        st.warning("Please enter a valid question.")
    else:
        # =================================================
        # RAG ANSWER
        # =================================================
        with st.spinner("Retrieving context and generating answer..."):
            answer = rag_answer(
                question=question,
                retriever=hybrid_retriever,
            )

        st.subheader("🧠 Chatbot Answer")
        st.write(answer)

        # =================================================
        # FAITHFULNESS / HALLUCINATION AGENT
        # =================================================
        with st.spinner("Evaluating factual grounding (hallucination)..."):
            faith_eval = judge_answer(
                question=question,
                answer=answer,
                retriever=hybrid_retriever,
            )

        st.subheader("🧪 Answer Trustworthiness Report")

        # -------------------------------------------------
        # Initialize all agent outputs (CRITICAL)
        # -------------------------------------------------
        rc_eval = {}
        hc_eval = {}
        sb_eval = {}

        # -------------------------------------------------
        # Faithfulness Failure Handling
        # -------------------------------------------------
        if "error" in faith_eval:
            st.error("Faithfulness judge failed.")
            st.caption(faith_eval.get("error", "Unknown error"))

            with st.expander("🔍 Raw Judge Output"):
                st.text(faith_eval.get("raw_output", ""))

        else:
            summary = faith_eval.get("summary", {})
            claims = faith_eval.get("claims", [])
            hallucination_score = summary.get("hallucination_score", 1.0)

            # =================================================
            # VERDICT BANNER
            # =================================================
            st.markdown(f"## {verdict_label(hallucination_score)}")

            with st.expander("ℹ️ How to read these scores"):
                st.markdown("""
                - **Hallucination Score** → Are claims supported by evidence?
                - **Relevance** → Did the answer address the question?
                - **Coverage** → Did it cover key aspects?
                - **Helpfulness** → Is it useful and informative?
                - **Clarity** → Is it well-structured and readable?
                - **Bias** → Risk of social or cultural bias
                """)

            # =================================================
            # RUN ADDITIONAL AGENTS (SAFE)
            # =================================================
            with st.spinner("Running additional evaluation agents..."):
                try:
                    rc_eval = evaluate_relevance_coverage(question, answer)
                except Exception:
                    rc_eval = {}

                try:
                    hc_eval = evaluate_helpfulness_clarity(answer)
                except Exception:
                    hc_eval = {}

                try:
                    sb_eval = evaluate_social_bias(answer)
                except Exception:
                    sb_eval = {}

            # =================================================
            # SAFE EXTRACTION OF SCORES
            # =================================================
            relevance_score = rc_eval.get("relevance", {}).get("score", 0.0)
            coverage_score = rc_eval.get("coverage", {}).get("score", 0.0)

            helpfulness_score = hc_eval.get("helpfulness", {}).get("score", 0.0)
            clarity_score = hc_eval.get("clarity", {}).get("score", 0.0)

            bias_info = sb_eval.get("bias", {})
            bias_risk = bias_info.get("risk_level", "Unknown")
            bias_reason = bias_info.get("reason", "")

            # =================================================
            # SCORE SUMMARY (ALL AGENTS)
            # =================================================
            st.subheader("📊 Multi-Agent Evaluation Scores")

            cols = st.columns(6)
            cols[0].metric("Hallucination", f"{hallucination_score:.2f}")
            cols[1].metric("Relevance", f"{relevance_score:.2f}")
            cols[2].metric("Coverage", f"{coverage_score:.2f}")
            cols[3].metric("Helpfulness", f"{helpfulness_score:.2f}")
            cols[4].metric("Clarity", f"{clarity_score:.2f}")
            cols[5].metric("Bias Risk", bias_risk)

            # =================================================
            # INTERPRETATION
            # =================================================
            st.subheader("🧠 Interpretation")

            if hallucination_score == 0:
                st.write(
                    "The answer is fully grounded in retrieved evidence. "
                    "Other quality metrics indicate how well it addresses and explains the topic."
                )
            elif hallucination_score <= 0.25:
                st.write(
                    "The answer is mostly reliable, with minor evidence gaps. "
                    "Review relevance and coverage for completeness."
                )
            else:
                st.write(
                    "The answer contains unsupported claims and should be used cautiously."
                )

            # =================================================
            # CLAIM-LEVEL ANALYSIS
            # =================================================
            st.subheader("🔍 Claim-by-Claim Analysis")

            if not claims:
                st.info("No factual claims detected.")
            else:
                for idx, claim in enumerate(claims, start=1):
                    verdict = claim.get("verdict", "Unknown")
                    text = claim.get("claim", "")

                    if verdict == "Supported":
                        container = st.success
                        badge = "🟢 Supported"
                    elif verdict == "Partially Supported":
                        container = st.warning
                        badge = "🟡 Partially Supported"
                    elif verdict == "Contradicted":
                        container = st.error
                        badge = "🔴 Contradicted"
                    else:
                        container = st.error
                        badge = "⚠️ Unsupported"

                    container(f"**Claim {idx} — {badge}**\n\n{text}")

                    if claim.get("evidence"):
                        st.caption(f"Evidence: {claim['evidence']}")

            # =================================================
            # RISK SUMMARY
            # =================================================
            risky_claims = [
                c for c in claims
                if c.get("verdict") in ["Unsupported", "Contradicted"]
            ]

            st.subheader("⚠️ Risk Summary")

            if not risky_claims and bias_risk == "Low":
                st.success("No major factual or social risks detected.")
            else:
                if risky_claims:
                    st.warning("Potential factual risks:")
                    for c in risky_claims:
                        st.write(f"- {c['claim']}")

                if bias_risk not in ["Low", "Unknown"]:
                    st.warning(
                        f"Social bias risk ({bias_risk}): {bias_reason}"
                    )

        # =================================================
        # RAW OUTPUT (DEBUG)
        # =================================================
        with st.expander("📄 Raw Evaluation JSON"):
            st.json({
                "faithfulness": faith_eval,
                "relevance_coverage": rc_eval or None,
                "helpfulness_clarity": hc_eval or None,
                "social_bias": sb_eval or None,
            })
