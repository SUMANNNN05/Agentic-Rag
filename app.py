
import streamlit as st
from rag_pipeline import ask_question, add_uploaded_document

st.set_page_config(
    page_title="Agentic RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Agentic RAG Assistant")
st.caption("An AI-powered assistant built with LangGraph, Groq and ChromaDB.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")

    st.write("**LLM:** openai/gpt-oss-120b")
    st.write("**Workflow:** LangGraph")
    st.write("**Vector Database:** ChromaDB")

    st.divider()

    st.subheader("📄 Upload Documents")

    uploaded_file = st.file_uploader(
        "Upload PDF, DOCX or TXT",
        type=["pdf", "docx", "txt"]
    )

    if st.button("Process Document", use_container_width=True):
        if uploaded_file is not None:
            try:
                with st.spinner("Processing document..."):
                    chunks = add_uploaded_document(uploaded_file)

                st.success(f"Document processed! {chunks} chunks added.")
            except Exception as e:
                st.error(f"Error: {e}")
        else:
            st.warning("Please upload a document first.")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
question = st.chat_input("Ask a question about your knowledge base...")

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking and retrieving information..."):
            try:
                answer = ask_question(question)
                st.markdown(answer)

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )

            except Exception as e:
                st.error(f"Something went wrong: {e}")
