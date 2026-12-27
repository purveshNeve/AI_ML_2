import fitz

def extract_pdf_text(pdf_path):
    doc = fitz.open(pdf_path)
    pages = []
    for page_number, page in enumerate(doc):
        text = page.get_text("text")
        if text.strip():
            pages.append({
                "page": page_number + 1,
                "text": text
            })
    doc.close()
    return pages