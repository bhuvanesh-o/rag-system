# src/chunker.py
# Splits pages into overlapping chunks that respect sentence boundaries

import nltk
from nltk import sent_tokenize

nltk.download("punkt",     quiet=True)
nltk.download("punkt_tab", quiet=True)

def chunk_pages(pages: list[dict], max_chars: int = 500, overlap_sentences: int = 2) -> list[dict]:
    """
    Splits pages into sentence-aware overlapping chunks.
    
    Args:
        pages:              output from parse_pdf()
        max_chars:          max characters per chunk
        overlap_sentences:  sentences to repeat between chunks
        
    Returns:
        list of dicts with chunk_id, page_num, text
    """
    all_chunks = []

    for page in pages:
        sentences  = sent_tokenize(page["text"])
        page_num   = page["page_num"]

        current_chunk  = []
        current_length = 0
        i = 0

        while i < len(sentences):
            sentence = sentences[i]

            if current_length + len(sentence) > max_chars and current_chunk:
                all_chunks.append({
                    "chunk_id": len(all_chunks),
                    "page_num": page_num,
                    "text":     " ".join(current_chunk)
                })

                # overlap — keep last N sentences
                current_chunk  = current_chunk[-overlap_sentences:]
                current_length = sum(len(s) for s in current_chunk)

            current_chunk.append(sentence)
            current_length += len(sentence)
            i += 1

        # save last remaining chunk
        if current_chunk:
            all_chunks.append({
                "chunk_id": len(all_chunks),
                "page_num": page_num,
                "text":     " ".join(current_chunk)
            })

    print(f"Created {len(all_chunks)} chunks from {len(pages)} pages")
    return all_chunks