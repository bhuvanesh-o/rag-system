# 📄 PDF RAG Pipeline

> Ask questions about any PDF using semantic search + LLM — powered by FAISS, SentenceTransformers, and OpenRouter.

---

## What It Does

This is a **Retrieval-Augmented Generation (RAG)** pipeline that lets you chat with any PDF document. You point it at a PDF, and it lets you ask natural language questions — getting precise, grounded answers pulled directly from the document.

No hallucinations. If the answer isn't in the PDF, it says so.

---

## How It Works

```
PDF → parser.py → chunker.py → embedder.py → retriever.py → pipeline.py → Answer
```

| Step | File | What it does |
|---|---|---|
| 1. Parse | `parser.py` | Extracts text page-by-page using PyMuPDF |
| 2. Chunk | `chunker.py` | Splits text into sentence-aware overlapping chunks |
| 3. Embed | `embedder.py` | Encodes chunks into dense vectors (384-dim) |
| 4. Index | `retriever.py` | Builds a FAISS index for fast similarity search |
| 5. Retrieve + Rerank | `retriever.py` | FAISS retrieves top-k candidates → cross-encoder reranks |
| 6. Answer | `pipeline.py` | Builds a grounded prompt and queries an LLM via OpenRouter |

---

## Project Structure

```
.
├── data/
│   └── paper.pdf           # Your PDF goes here
├── src/
│   ├── parser.py           # PDF text extraction (PyMuPDF)
│   ├── chunker.py          # Sentence-aware overlapping chunker
│   ├── embedder.py         # SentenceTransformer embeddings
│   ├── retriever.py        # FAISS index + cross-encoder reranker
│   └── pipeline.py         # End-to-end RAG pipeline + LLM calls
├── main.py                 # Entry point
├── api_key.env.example     # API key template
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/your-username/pdf-rag-pipeline.git
cd pdf-rag-pipeline
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your API key

Copy the example env file and paste your [OpenRouter](https://openrouter.ai) API key:

```bash
cp api_key.env.example api_key.env
```

Then edit `api_key.env`:

```
api_key=sk-or-v1-your-key-here
```

### 4. Add your PDF

Drop your PDF into the `data/` folder and update the path in `main.py`:

```python
rag = RAGPipeline("data/your_paper.pdf")
```

---

## Usage

### Scripted questions

```python
from src.pipeline import RAGPipeline

rag = RAGPipeline("data/paper.pdf")

rag.ask("What is the main contribution of this paper?")
rag.ask("What datasets were used in the experiments?")
rag.ask("What are the limitations of this approach?")
```

### Interactive chat mode

```bash
python main.py
```

```
=== Chat with your PDF ===
Type 'quit' to exit

Your question: What models were compared?
Q: What models were compared?

Retrieved 3 chunks:
  Page 6 | CE: 9.2341 | XGBoost performed best in achieving our objective...
  ...

A: The paper compared three models: XGBoost, LSTM, and ARIMA...
```

---

## Models Used

| Role | Model |
|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM | Free models via OpenRouter (Llama 3.3 70B, Gemma 3 27B, etc.) |

The pipeline tries free OpenRouter models in sequence — if one is rate-limited, it falls back to the next.

---

## Notes & Limitations

- **FAISS index is not persisted** — it's rebuilt from scratch on every run. For large PDFs this adds startup time.
- **Free LLMs may be rate-limited** — if all models are busy, the pipeline will tell you to wait and retry.
- **Best on text-based PDFs** — scanned/image-only PDFs won't work without an OCR step.
- **Context window** — only the top 3 reranked chunks are sent to the LLM, so very spread-out answers may be incomplete.

---

## Requirements

```
pymupdf==1.24.3
nltk==3.8.1
sentence-transformers==3.0.1
transformers==4.41.2
torch==2.3.1
faiss-cpu==1.8.0
numpy==1.26.4
openai==1.30.1
python-dotenv==1.0.1
```
