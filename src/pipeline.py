# src/pipeline.py
# Ties everything together into one clean RAG pipeline

import os
import time
from openai import OpenAI
from dotenv import load_dotenv

from src.parser    import parse_pdf
from src.chunker   import chunk_pages
from src.embedder  import embed_chunks
from src.retriever import build_index, retrieve_and_rerank

# load API key
load_dotenv("api_key.env")
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("api_key")
)

FREE_MODELS = [
    "meta-llama/llama-3.3-70b-instruct:free",
    "openai/gpt-oss-120b:free",
    "google/gemma-3-27b-it:free",
    "nousresearch/hermes-3-llama-3.1-405b:free",
    "google/gemma-3-12b-it:free",
]


def get_ai_response(prompt: str) -> str:
    """Tries free models one by one until one works."""
    for model_name in FREE_MODELS:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.choices[0].message.content
        except Exception:
            time.sleep(2)
            continue
    return "All models are rate limited. Please wait and try again."


def build_prompt(query: str, chunks: list[dict]) -> str:
    """Builds a grounded prompt from query + retrieved chunks."""
    context = "\n\n---\n\n".join([
        f"[Page {r['page_num']}]\n{r['text']}"
        for r in chunks
    ])
    return f"""You are a helpful research assistant.
Answer the user's question using ONLY the context provided below.
If the answer is not in the context, say "I could not find this in the document."
Be concise and specific.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:"""


class RAGPipeline:
    """
    Modular RAG Pipeline for document-level question answering.
    
    Usage:
        rag = RAGPipeline("paper.pdf")
        answer = rag.ask("What is the main contribution?")
    """

    def __init__(self, pdf_path: str):
        print(f"Initializing RAG pipeline for: {pdf_path}")
        
        # Step 1 - Parse
        self.pages  = parse_pdf(pdf_path)
        
        # Step 2 - Chunk
        self.chunks = chunk_pages(self.pages)
        
        # Step 3 - Embed
        self.embeddings = embed_chunks(self.chunks)
        
        # Step 4 - Index
        self.index = build_index(self.embeddings)
        
        print("Pipeline ready!")

    def ask(self, query: str, k_retrieve: int = 20, k_final: int = 3, verbose: bool = True) -> str:
        """
        Ask a question about the document.
        
        Args:
            query:      your question
            k_retrieve: chunks to retrieve with FAISS
            k_final:    chunks to keep after reranking
            verbose:    print retrieved context
            
        Returns:
            answer string from LLM
        """
        # retrieve + rerank
        results = retrieve_and_rerank(query, self.chunks, self.index, k_retrieve, k_final)

        # build prompt
        prompt = build_prompt(query, results)

        # get answer
        answer = get_ai_response(prompt)

        if verbose:
            print(f"\nQ: {query}")
            print(f"\nRetrieved {len(results)} chunks:")
            for r in results:
                print(f"  Page {r['page_num']} | CE: {r['ce_score']:.4f} | {r['text'][:100]}...")
            print(f"\nA: {answer}\n")

        return answer