# 🤖 Agentic RAG — Intelligent Document Question Answering

An Agentic Retrieval-Augmented Generation (RAG) application that combines **LangGraph, LangChain, Groq LLMs, Hugging Face embeddings, and ChromaDB** to retrieve relevant information and generate context-aware answers.

The project extends a traditional RAG pipeline with an agentic workflow and a Streamlit interface, allowing users to interact with a knowledge base and upload their own documents.

## ✨ Features

- **Agentic RAG Workflow:** Uses LangGraph to coordinate retrieval and response-generation steps.
- **LLM Integration:** Uses Groq API with `openai/gpt-oss-120b` for language generation.
- **Semantic Search:** Generates embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
- **Vector Database:** Uses ChromaDB to store and retrieve document embeddings.
- **Document Upload:** Upload PDF, DOCX, and TXT files through the Streamlit interface.
- **Document Processing:** Splits uploaded documents into smaller chunks before indexing.
- **Interactive Chat Interface:** Ask questions through a conversational Streamlit UI.
- **Web-Based Knowledge Base:** Includes selected articles from Lilian Weng's blog as an initial knowledge source.

## 🏗️ Architecture

```text
                 USER
                   |
                   v
          STREAMLIT INTERFACE
                   |
          +--------+--------+
          |                 |
          v                 v
    User Question      Document Upload
          |                 |
          |                 v
          |          Document Loaders
          |                 |
          |                 v
          |          Text Splitting
          |                 |
          |                 v
          |          Hugging Face
          |            Embeddings
          |                 |
          |                 v
          |              ChromaDB
          |                 |
          +--------+--------+
                   |
                   v
            LANGGRAPH AGENT
                   |
                   v
           RETRIEVAL TOOL
                   |
                   v
          RELEVANT DOCUMENTS
                   |
                   v
             GROQ LLM
                   |
                   v
            GENERATED ANSWER
                   |
                   v
             USER RESPONSE
```

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| LLM Provider | Groq |
| Language Model | openai/gpt-oss-120b |
| Agent Orchestration | LangGraph |
| LLM Framework | LangChain |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Frontend | Streamlit |
| Document Processing | PyPDF, Docx2txt, TextLoader |
| Environment Management | Python Virtual Environment |

## 📂 Project Structure

```text
Agentic-Rag/
│
├── app.py                       # Streamlit application
├── rag_pipeline.py              # RAG and agentic workflow
├── requirements.txt             # Python dependencies
├── langgraph_agentic_rag.ipynb  # Original development notebook
├── .env                         # API credentials (not committed)
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/SUMANNNN05/Agentic-Rag.git
cd Agentic-Rag
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from [Groq Console](https://console.groq.com/).

**Security:** Never commit your `.env` file or expose your API key publicly.

### 5. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## 📄 How to Use

1. Launch the Streamlit application.
2. Upload a PDF, DOCX, or TXT document using the sidebar.
3. Select **Process Document** to load, split, embed, and index the document.
4. Enter a question in the chat interface.
5. The application uses its retrieval workflow to find relevant information and generate a response.

The initial knowledge base also includes selected web articles on AI agents, prompt engineering, and adversarial attacks.

## 🔄 RAG Workflow

The application follows these major stages:

1. **Document Ingestion:** Loads source articles and user-uploaded documents.
2. **Text Splitting:** Divides documents into smaller chunks for retrieval.
3. **Embedding Generation:** Converts text chunks into vector representations.
4. **Vector Storage:** Stores embeddings in ChromaDB.
5. **Question Processing:** Receives a user's natural-language question.
6. **Agentic Retrieval:** Uses a LangGraph workflow and retrieval tool to obtain relevant context.
7. **Response Generation:** Sends the retrieved context and question to the Groq-powered LLM.
8. **Answer Delivery:** Displays the generated response in the Streamlit chat interface.

## 🔐 Environment Variables

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | API key required to access Groq's language models |

## ⚠️ Current Limitations

- Uploaded documents are added to the application's shared ChromaDB knowledge base.
- The current ChromaDB setup uses in-memory storage; uploaded documents may not persist after an application restart.
- The application does not currently provide user-specific document isolation or document deletion.
- Generated answers depend on the relevance and quality of retrieved information.

## 🚀 Future Improvements

- Persistent vector database storage.
- Source citations and document-level references in responses.
- Improved retrieval evaluation and answer-quality assessment.
- User-specific document collections.
- Document management and deletion.
- Deployment with persistent cloud storage.
- Enhanced monitoring of agent decisions and retrieval steps.

## 👨‍💻 Author

**Suman Mondal**

B.Tech Computer Science and Engineering | Aspiring Software Developer

- GitHub: [SUMANNNN05](https://github.com/SUMANNNN05)
- LinkedIn: [Suman Mondal](https://www.linkedin.com/in/suman-mondal-74b289372/)

---

⭐ If you find this project interesting, consider giving the repository a star!

**Built to explore agentic workflows, semantic retrieval, and practical LLM-powered applications.**
