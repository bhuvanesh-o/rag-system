# src/parser.py
# Handles PDF parsing - extracts text page by page

import fitz  # PyMuPDF

def parse_pdf(file_path: str) -> list[dict]:
    """
    Opens a PDF and extracts text page by page.
    
    Args:
        file_path: path to the PDF file
        
    Returns:
        list of dicts with page_num and text
    """
    doc = fitz.open(file_path)
    pages = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()
        text = text.strip()

        if text:  # skip empty pages
            pages.append({
                "page_num": page_num + 1,
                "text": text
            })

    doc.close()
    print(f"Parsed {len(pages)} pages from {file_path}")
    return pages