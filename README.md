# Agentic RAG with LangGraph

An agentic RAG system built with LangGraph, adapted from the official 
[LangGraph agentic RAG tutorial](https://github.com/langchain-ai/langgraph/blob/main/examples/rag/langgraph_agentic_rag.ipynb).

## What I changed
- Swapped OpenAI (ChatOpenAI, OpenAIEmbeddings) for a free stack:
  - **Groq** (Llama 3.3 70B) for the chat/reasoning model
  - **HuggingFace sentence-transformers** for embeddings (runs locally, no API cost)
- Result: fully functional agentic RAG pipeline with zero paid API dependency.

## How it works
The agent decides whether retrieval is needed, grades document relevance, 
rewrites the query if results are poor, and generates a final grounded answer — 
all orchestrated as a LangGraph state machine.

## Setup
1. `pip install -r requirements.txt`
2. Add your own `GROQ_API_KEY` to a `.env` file
3. Run the notebook cell by cell
