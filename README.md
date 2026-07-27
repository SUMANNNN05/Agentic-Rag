# Agentic RAG System

An autonomous retrieval-augmented generation (RAG) pipeline that goes beyond static retrieve-then-generate patterns. Instead of blindly fetching documents for every query, the system reasons about *when* retrieval is needed, evaluates the *quality* of what it retrieves, and *self-corrects* by reformulating queries when results fall short — before producing a final grounded answer.

## Tech Stack

- **LangGraph** — orchestrates the agent as a stateful graph, where each node represents a decision point (retrieve, grade, rewrite, generate) rather than a fixed linear chain
- **Groq (Llama 3.3 70B)** — powers the reasoning, relevance grading, and answer generation, served via Groq's low-latency inference API
- **HuggingFace Sentence Transformers** (`all-MiniLM-L6-v2`) — converts documents and queries into dense vector embeddings locally, without relying on an external embeddings API
- **ChromaDB** — a lightweight vector database that stores document embeddings and performs similarity search to retrieve relevant chunks
- **LangChain** — provides the document loaders, text splitters, and prompt/output-parsing utilities that connect the pieces together

## How It Works

The system is modeled as a **state graph** with the following flow:

1. **Agent node** — receives the user's question and decides whether external knowledge is needed to answer it, or whether it can respond directly. If retrieval is needed, it invokes a retriever tool.
2. **Retrieval** — relevant document chunks are pulled from the vector store based on semantic similarity to the query.
3. **Grading node** — a dedicated LLM call evaluates whether the retrieved documents are actually relevant to the question, returning a binary relevance judgment rather than assuming retrieval always succeeds.
4. **Conditional branching:**
   - If documents are relevant → proceed to **generate** a final answer grounded in that context.
   - If documents are *not* relevant → proceed to **rewrite**, where the query is reformulated to better capture the user's underlying intent, and retrieval is attempted again.
5. **Generate node** — produces a concise, context-grounded answer using the retrieved documents as supporting evidence.

This loop (retrieve → grade → rewrite if needed → retry) is what distinguishes *agentic* RAG from traditional RAG: the system can recover from poor initial retrieval instead of generating an answer from irrelevant context.

## Applications

This architecture generalizes well beyond the demo dataset used here (AI/LLM blog posts) to any domain requiring reliable, source-grounded question answering:

- **Enterprise knowledge assistants** — answering employee queries over internal documentation, policies, or wikis with reduced hallucination risk
- **Customer support automation** — grounding responses in product documentation, with self-correction when the first retrieval attempt misses the mark
- **Research and literature assistants** — querying academic papers or technical reports where irrelevant retrieval would otherwise produce misleading answers
- **Domain-specific Q&A systems** (legal, medical, financial) — where relevance grading is critical, since acting on ungrounded or irrelevant context carries real risk

## Setup
1. `pip install -r requirements.txt`
2. Add your own `GROQ_API_KEY` to a `.env` file
3. Run the notebook cell by cell
