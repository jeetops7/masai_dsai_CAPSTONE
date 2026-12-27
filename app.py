"""Part E4: the care console. Local only:  streamlit run app.py"""
import json

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import Store, answer, load_articles


@st.cache_resource
def load_assistant():
    """Read the selected configuration and embed the articles once per server, not once per click."""
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        config = json.load(f)
    return config, Store(load_articles(), config["strategy"])


config, store = load_assistant()
if "history" not in st.session_state:
    st.session_state.history = []

st.title("Airtel care desk assistant")
st.caption("Answers come only from the help-centre articles. Synthetic data, offline stand-in model.")
question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = "Blocked: " + decision
        st.warning(outcome)
    else:
        outcome = answer(store, question, config["k"], config["threshold"])
        if outcome in (FALLBACK, REFUSAL):
            st.error(outcome)
        else:
            st.success(outcome)
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("### History")
for item in reversed(st.session_state.history):
    st.sidebar.divider()
    st.sidebar.markdown("**Q:** %s" % item["question"])
    st.sidebar.markdown(item["outcome"])
