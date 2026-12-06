

import os
import streamlit as st
import requests


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:7860").rstrip("/")


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Aurora Stays",
    page_icon="🏨",
    layout="wide"
)


# ---------------------------------------------------------
# Sidebar  -  Model parameters
# ---------------------------------------------------------

with st.sidebar:

    st.header("⚙️ Parameters")

    k = st.slider(
        "k (chunks to retrieve)",
        min_value=1,
        max_value=10,
        value=3,
        help="Number of relevant chunks fetched from the vector store."
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1,
        help="Higher values make the output more creative; lower values make it more focused."
    )

    max_tokens = st.slider(
        "Max tokens",
        min_value=64,
        max_value=2048,
        value=512,
        step=64,
        help="Maximum number of tokens in the generated answer."
    )


# ---------------------------------------------------------
# Main area
# ---------------------------------------------------------

st.title("🏨 Aurora Stays")
st.write("Ask a question about Aurora Stays policies.")


# ---------------------------------------------------------
# Response type selection (two options only)
# ---------------------------------------------------------

response_type = st.radio(
    "Response mode",
    ["Answer only", "Answer + Relevant Chunks"],
    horizontal=True
)


# ---------------------------------------------------------
# Query input
# ---------------------------------------------------------

query = st.text_input(
    "Your question",
    placeholder="e.g., What is the pet fee at ASH-MIA Brickell?"
)


# ---------------------------------------------------------
# Submit
# ---------------------------------------------------------

if st.button("Submit", type="primary"):
    st.session_state.pop("last_response", None)
    st.session_state.pop("answer_feedback", None)

    if not query.strip():
        st.warning("Please enter a question.")

    else:

        # Pick endpoint
        if response_type == "Answer only":
            endpoint = "/v1/answer"
        else:
            endpoint = "/v1/answer_with_relevant_chunks"

        # Build request payload with parameters
        payload = {
            "query": query,
            "k": k,
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        try:
            with st.spinner("Thinking…"):
                response = requests.post(
                    f"{BACKEND_URL}{endpoint}",
                    json=payload,
                    timeout=(10, 620)
                )

            if response.status_code == 200:

                st.session_state["last_response"] = (query, response_type, response.json())

            else:
                st.error(
                    f"Unable to get a response from the RAG API. "
                    f"Status code: {response.status_code}"
                )

        except requests.exceptions.RequestException:
            st.error(
                "Unable to connect to the RAG API. "
                "Please make sure the backend service is running."
            )


# Keep the answer visible when feedback buttons trigger a Streamlit rerun.
last_response = st.session_state.get("last_response")
if last_response is not None:
    submitted_query, submitted_response_type, result = last_response

    # Release only a score-approved answer; missing routing fails closed.
    score = result.get("composite_score")
    approved = (
        result.get("routing") == "AUTO ANSWER"
        and isinstance(score, (int, float)) and not isinstance(score, bool)
        and 0.75 <= score <= 1
    )
    if approved:
        st.success("Auto Answer")
        st.subheader("Answer")
        st.write(result["answer"])
        st.caption(f"Quality score: {score:.1%}")

        st.write("Was this answer helpful?")
        feedback = st.session_state.get("answer_feedback")
        thumbs_up, thumbs_down = st.columns(2)
        thumbs_up.button(
            "👍 Helpful",
            disabled=feedback is not None,
            on_click=st.session_state.update,
            args=({"answer_feedback": "😊"},),
        )
        thumbs_down.button(
            "👎 Not helpful",
            disabled=feedback is not None,
            on_click=st.session_state.update,
            args=({"answer_feedback": "😢"},),
        )
        if feedback:
            st.write(f"{feedback} Thanks for your feedback.")
    elif result.get("routing") == "OUT OF SCOPE":
        st.info(result["answer"])
    else:
        low_score = isinstance(score, (int, float)) and not isinstance(score, bool) and 0 <= score < 0.75
        st.subheader("Manual Lookup (score < 75%)" if low_score else "Manual Lookup")
        if result.get("routing") == "MANUAL LOOKUP" and result.get("answer"):
            st.warning(result["answer"])
        else:
            st.warning(
                "I couldn’t verify an answer you can rely on. "
                "Please check the relevant policy manually or escalate to the back-office helpdesk."
            )

    if submitted_response_type == "Answer + Relevant Chunks":
        st.subheader("Relevant Chunks")
        for i, chunk in enumerate(result.get("relevant_chunks", []), start=1):
            with st.expander(f"Chunk {i}"):
                st.write(chunk)
