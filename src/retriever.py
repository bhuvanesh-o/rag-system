# src/retriever.py
# FAISS vector index + cross encoder reranking

import faiss
import numpy as np
from sentence_transformers import CrossEncoder
from src.embedder import embed_query

# load cross encoder once
cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def build_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Builds a FAISS index from chunk embeddings.
    
    Args:
        embeddings: numpy array from embed_chunks()
        
    Returns:
        FAISS index ready for search
    """
    embeddings_f32 = embeddings.astype(np.float32)
    faiss.normalize_L2(embeddings_f32)

    dimension = embeddings_f32.shape[1]
    index     = faiss.IndexFlatIP(dimension)
    index.add(embeddings_f32)

    print(f"FAISS index built with {index.ntotal} vectors")
    return index


def retrieve_and_rerank(
    query:      str,
    chunks:     list[dict],
    index:      faiss.IndexFlatIP,
    k_retrieve: int = 20,
    k_final:    int = 3
) -> list[dict]:
    """
    Two stage retrieval:
    Stage 1 - FAISS finds top k_retrieve candidates
    Stage 2 - Cross encoder reranks to best k_final
    
    Args:
        query:      user question
        chunks:     list of chunk dicts
        index:      FAISS index
        k_retrieve: candidates to retrieve
        k_final:    final results to return
        
    Returns:
        list of top k_final reranked chunks
    """
    # Stage 1 - FAISS
    query_embedding = embed_query(query).astype(np.float32)
    faiss.normalize_L2(query_embedding)
    distances, indices = index.search(query_embedding, k=k_retrieve)

    candidates = []
    for i, idx in enumerate(indices[0]):
        candidates.append({
            "chunk_id":   chunks[idx]["chunk_id"],
            "page_num":   chunks[idx]["page_num"],
            "faiss_score": float(distances[0][i]),
            "text":       chunks[idx]["text"]
        })

    # Stage 2 - Cross encoder reranking
    pairs     = [(query, c["text"]) for c in candidates]
    ce_scores = cross_encoder.predict(pairs)

    for i, candidate in enumerate(candidates):
        candidate["ce_score"] = float(ce_scores[i])

    reranked = sorted(candidates, key=lambda x: x["ce_score"], reverse=True)
    return reranked[:k_final]