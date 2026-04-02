# src/embedder.py
# Encodes text chunks into dense vectors using SentenceTransformers

import numpy as np
from sentence_transformers import SentenceTransformer

# load once at import time
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
model      = SentenceTransformer(MODEL_NAME)

def embed_chunks(chunks: list[dict]) -> np.ndarray:
    """
    Encodes all chunks into embeddings.
    
    Args:
        chunks: output from chunk_pages()
        
    Returns:
        numpy array of shape (num_chunks, 384)
    """
    texts      = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    print(f"Embedded {len(chunks)} chunks → shape {embeddings.shape}")
    return embeddings


def embed_query(query: str) -> np.ndarray:
    """
    Encodes a single query string into an embedding.
    
    Args:
        query: user question
        
    Returns:
        numpy array of shape (1, 384)
    """
    return model.encode([query], convert_to_numpy=True)