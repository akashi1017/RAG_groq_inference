# Multi-PDF RAG Chat Application (Groq Optimized)

A Retrieval-Augmented Generation (RAG) application that allows you to chat with multiple PDF documents using Groq's ultra-fast inference engine and local embeddings.

## Core Files
- **`app.py`**: The main Streamlit application containing the RAG pipeline and User Interface.
- **`main.py`**: A secondary entry point or utility script for the project.
- **`requirements_groq.txt`**: The specific dependency list for this Groq-optimized version.

## Setup Instructions

### 1. Create Virtual Environment
```bash
python -m venv .venv
# On Windows
.venv\Scripts\activate
# On Linux/macOS
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements_groq.txt
```

### 3. Get Groq API Key
1. Go to [Groq Cloud Console](https://console.groq.com/keys)
2. Create a new API key.

### 4. Create .env File
Create a `.env` file in the root directory and add your Groq API key:
```env
GROQ_API_KEY=gsk_your_actual_token_here
```

### 5. Run the Application
```bash
streamlit run app.py
```

## Usage
1. **Model Selection**: Choose your preferred LLM (e.g., Llama 3.3, Mixtral) from the sidebar.
2. **Upload Docs**: Drag and drop one or more PDF files.
3. **Process**: Click "Process" to extract text and build the vector index.
4. **Chat**: Ask questions in the text input box. The bot will respond using the relevant context from your PDFs.

## Technical Details
- **Embeddings**: Local CPU-based embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
- **Vector Store**: FAISS (Facebook AI Similarity Search).
- **LLM Engine**: Groq (for near-instant response times).
- **Orchestration**: LangChain.

---
