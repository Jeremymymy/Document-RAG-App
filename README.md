# 📚 Document RAG Assistant

A Retrieval-Augmented Generation (RAG) application centered on OpenAI API + LangChain + FAISS. It supports PDF/TXT/Markdown and web content, splits content into chunks, embeds them, stores vectors in FAISS, retrieves relevant chunks on query, and generates answers with an LLM.

## ✨ Core Features (RAG-first)

- **Content ingestion**:
  - PDF (`PyPDF`)
  - Plain text/Markdown (`TextLoader` / `UnstructuredMarkdownLoader`)
  - Web URL (`WebBaseLoader`)
  - Direct pasted text
- **Smart chunking**: `RecursiveCharacterTextSplitter` splits content into retrieval-friendly chunks.
- **Embeddings**: `OpenAIEmbeddings` for vectorization.
- **Vector store**: `FAISS` for similarity search.
- **Semantic retrieval**: fetch Top-K chunks per query.
- **Augmented generation**: feed retrieved chunks + question to OpenAI LLM (`gpt-3.5-turbo-instruct`).
- **Summary and statistics**:
  - Summarization (representative chunks → LLM)
  - Document stats (chunk count, word count, average length, topic analysis)

## 🧩 Architecture & Flow

1. Input source (file/URL/text) → load to LangChain `Document`.
2. Chunking via `RecursiveCharacterTextSplitter`.
3. Generate embeddings with `OpenAIEmbeddings`.
4. Build vector index via `FAISS.from_documents`.
5. On query, run vector similarity search to get Top-K chunks (`similarity_search`).
6. Compose prompt with chunks and question, call OpenAI LLM to generate the answer.

Key modules:
- Backend: `document_rag_helper.py` (loading, chunking, embeddings, retrieval, LLM calls)
- UI: `main.py` (minimal interface, query/summary/stats and export)

## 🛠 Installation & Run

### 1) Install dependencies
```bash
pip install -r requirements.txt
```

### 2) Start the app
```bash
streamlit run main.py
```

### OpenAI API Key (required)
You must provide a valid OpenAI API key before generating answers.
- Preferred: Enter your key in the UI (left sidebar) at runtime.
- Optional: Set `OPENAI_API_KEY` as an environment variable or use a `.env` file.

## 🚢 Run with Docker

This project ships with a production-ready `Dockerfile`. You can run the app fully containerized without providing an environment variable at startup. The OpenAI API key can be entered directly in the Streamlit UI.

### Build the image
```bash
docker build -t document-rag-app .
```

### Run the container
```bash
docker run --rm -p 8501:8501 --name document-rag document-rag-app
```

Open the app at `http://localhost:8501`.

## 🎯 How to Use

- Choose an input method on the left: upload file(s), paste text, or enter a URL.
- Enter your OpenAI API Key in the left sidebar (required before generating any answers).
- Enter a question and click “Get Answer”. The system will: (1) build a vector index → (2) retrieve semantically → (3) generate the answer.
- Use “Document Info” to create summaries and view statistics.

## 🧪 Advanced Options

- **Top-K/Chunks**: Default retrieval `k=4` (adjust in `document_rag_helper.get_response_from_query`).
- **Model & temperature**: Defaults to `gpt-3.5-turbo-instruct` with `temperature=0.1` (adjust in helper).
- **Chunking**: `chunk_size=1000`, `chunk_overlap=100` (tweak in the indexing flow).

## 🖥 UI Features

- Query history (reusable) and export query history (click Export to auto-download).
- Right column includes document summary/stats, history, and quick actions.

## ⚠️ Notes & Limitations

- A valid OpenAI API Key is required; be mindful of usage limits and costs.
- Retrieval quality depends on document quality, chunking strategy, and the `k` value.
- `unstructured` and PDF parsing may vary on certain files; consider preprocessing or alternative loaders if needed.

## 📄 License

This project is for learning and internal experimentation. Please review the licenses and terms of third-party services and models you use.
