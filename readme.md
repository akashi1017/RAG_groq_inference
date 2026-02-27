# Multi-PDF RAG Chat Application

## Setup Instructions

### 1. Create Virtual Environment with uv
```bash
uv venv
.venv\Scripts\activate
```

### 2. Install Dependencies
```bash
uv pip install -r requirements.txt
```

### 3. Get HuggingFace API Token
1. Go to https://huggingface.co/settings/tokens
2. Create a new token (read access is sufficient)
3. Copy the token

### 4. Create .env File
```bash
cp .env.example .env
```
Then edit `.env` and add your HuggingFace token:
```
HUGGINGFACEHUB_API_TOKEN=hf_your_actual_token_here
```

### 5. Run the Application
```bash
streamlit run app.py
```

## Usage
1. Upload one or more PDF files using the sidebar
2. Click "Process" to index the documents
3. Ask questions about your documents in the text input
4. The AI will answer based on the content of your PDFs

## Troubleshooting

### "Processing" gets stuck
- The instructor-base embedding model downloads ~1GB on first use
- Processing large PDFs takes time - be patient
- Check your internet connection

### LangChain errors
- Make sure your HUGGINGFACEHUB_API_TOKEN is correctly set in .env
- Verify all dependencies are installed: `uv pip list`

### No text extracted from PDFs
- Some PDFs are image-based and need OCR
- Try with text-based PDFs first

## Notes
- First run will download the embedding model 
- Processing time depends on PDF size and number of pages
- The app uses CPU-based embeddings (no GPU required)