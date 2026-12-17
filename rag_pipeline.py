import tempfile
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

import os

from dotenv import load_dotenv
from typing import Annotated, Literal, Sequence, TypedDict

from pydantic import BaseModel, Field

from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools.retriever import create_retriever_tool
import os
os.environ["USER_AGENT"] = "AgenticRAG/1.0"
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition


# --------------------------------------------------
# 1. ENVIRONMENT CONFIGURATION
# --------------------------------------------------

load_dotenv()

os.environ["USER_AGENT"] = "AgenticRAG/1.0"

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found in .env file")

MODEL_NAME = "openai/gpt-oss-120b"


# --------------------------------------------------
# 2. DOCUMENT LOADING AND VECTOR DATABASE
# --------------------------------------------------

urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

docs = [WebBaseLoader(url).load() for url in urls]
docs_list = [doc for sublist in docs for doc in sublist]

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=100,
    chunk_overlap=50
)

doc_splits = text_splitter.split_documents(docs_list)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents=doc_splits,
    collection_name="rag-chroma",
    embedding=embeddings,
)

retriever = vectorstore.as_retriever()

retriever_tool = create_retriever_tool(
    retriever,
    "retrieve_documents",
    "Search the knowledge base, including the original web articles and user-uploaded documents, to find information relevant to the user's question."
)

tools = [retriever_tool]


# --------------------------------------------------
# 3. LANGGRAPH STATE
# --------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


# --------------------------------------------------
# 4. DOCUMENT GRADING
# --------------------------------------------------

def grade_documents(state) -> Literal["generate", "rewrite"]:

    class Grade(BaseModel):
        binary_score: str = Field(
            description="Relevance score: yes or no"
        )

    model = ChatGroq(
        temperature=0,
        model=MODEL_NAME
    )

    llm_with_tool = model.with_structured_output(Grade)

    prompt = PromptTemplate(
        template="""You are a grader assessing document relevance.

Retrieved document:
{context}

User question:
{question}

If the document contains relevant information, return yes.
Otherwise, return no.""",
        input_variables=["context", "question"],
    )

    chain = prompt | llm_with_tool

    messages = state["messages"]

    question = messages[0].content
    docs = messages[-1].content

    result = chain.invoke({
        "question": question,
        "context": docs
    })

    if result.binary_score.lower() == "yes":
        return "generate"

    return "rewrite"


# --------------------------------------------------
# 5. AGENT NODE
# --------------------------------------------------

def agent(state):

    model = ChatGroq(
        temperature=0,
        model=MODEL_NAME
    )

    model = model.bind_tools(tools)

    response = model.invoke(state["messages"])

    return {"messages": [response]}


# --------------------------------------------------
# 6. QUERY REWRITING NODE
# --------------------------------------------------

def rewrite(state):

    question = state["messages"][0].content

    prompt = HumanMessage(
        content=f"""Improve this question for document retrieval.
Preserve its original meaning.

Question: {question}

Return only the improved question."""
    )

    model = ChatGroq(
        temperature=0,
        model=MODEL_NAME
    )

    response = model.invoke([prompt])

    return {"messages": [response]}


# --------------------------------------------------
# 7. ANSWER GENERATION NODE
# --------------------------------------------------

def generate(state):

    messages = state["messages"]

    question = messages[0].content
    docs = messages[-1].content

    prompt = ChatPromptTemplate.from_template(
        """You are an assistant for question-answering tasks.

Use the retrieved context to answer the question.
If the answer is not present in the context, say you don't know.
Keep your answer concise.

Question: {question}

Context: {context}

Answer:"""
    )

    llm = ChatGroq(
        model=MODEL_NAME,
        temperature=0
    )

    rag_chain = prompt | llm | StrOutputParser()

    response = rag_chain.invoke({
        "question": question,
        "context": docs
    })

    return {"messages": [response]}


# --------------------------------------------------
# 8. BUILD LANGGRAPH WORKFLOW
# --------------------------------------------------

workflow = StateGraph(AgentState)

workflow.add_node("agent", agent)
workflow.add_node("retrieve", ToolNode(tools))
workflow.add_node("rewrite", rewrite)
workflow.add_node("generate", generate)

workflow.add_edge(START, "agent")

workflow.add_conditional_edges(
    "agent",
    tools_condition,
    {
        "tools": "retrieve",
        END: END,
    },
)

workflow.add_conditional_edges(
    "retrieve",
    grade_documents,
)

workflow.add_edge("rewrite", "agent")
workflow.add_edge("generate", END)

graph = workflow.compile()


# --------------------------------------------------
# 9. FUNCTION FOR STREAMLIT
# --------------------------------------------------

def ask_question(question: str) -> str:

    if not question.strip():
        return "Please enter a question."

    result = graph.invoke({
        "messages": [
            HumanMessage(content=question)
        ]
    })

    final_message = result["messages"][-1]

    if hasattr(final_message, "content"):
        return final_message.content

    return str(final_message)


def add_uploaded_document(uploaded_file):
    """
    Process an uploaded PDF, DOCX, or TXT file
    and add its content to the existing ChromaDB vector store.
    """

    file_extension = Path(uploaded_file.name).suffix.lower()

    loader_map = {
        ".pdf": PyPDFLoader,
        ".docx": Docx2txtLoader,
        ".txt": TextLoader
    }

    if file_extension not in loader_map:
        raise ValueError("Unsupported file type. Upload PDF, DOCX, or TXT.")

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=file_extension
    ) as temp_file:
        temp_file.write(uploaded_file.getvalue())
        temp_path = temp_file.name

    try:
        # Extract document text
        loader = loader_map[file_extension](temp_path)
        documents = loader.load()

        if not documents or not any(doc.page_content.strip() for doc in documents):
            raise ValueError("No readable text found in this document.")

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = splitter.split_documents(documents)

        # Add document metadata
        for chunk in chunks:
            chunk.metadata["source"] = uploaded_file.name

        # Add chunks to existing ChromaDB
        vectorstore.add_documents(chunks)

        return len(chunks)

    finally:
        Path(temp_path).unlink(missing_ok=True)
