"""Streamlit interface for the PIB RAG assistant."""
import streamlit as st

from pibrag.generation import RAGAssistant
from pibrag.config import TOP_K

st.set_page_config(page_title="India's Health Transformation Q&A", page_icon="🏥")
st.title("India's Health Transformation: Q&A")
st.caption("Answers are generated only from the PIB backgrounder 'India's Health Transformation'.")


@st.cache_resource
def load_assistant():
    return RAGAssistant()


try:
    assistant = load_assistant()
except RuntimeError as e:
    st.error(str(e))
    st.stop()

k = st.sidebar.slider("Chunks retrieved (top-k)", 1, 8, TOP_K)
st.sidebar.markdown("**Try:**\n- What is AB-PMJAY?\n- What is PM-ABHIM?\n- How does eSanjeevani work?\n- What is being done against tuberculosis?")

question = st.text_input("Ask a question")
if question:
    with st.spinner("Searching the document..."):
        result = assistant.ask(question, k=k)
    st.subheader("Answer")
    st.write(result["answer"])
    st.subheader("Chunks used")
    for n, h in enumerate(result["sources"], 1):
        with st.expander(f"[{n}] {h['title']} (similarity {h['score']:.2f})"):
            st.write(h["text"])
