
from genAi.loader.document_loder import extract_pdf_text
from genAi.text_splitter.splitter import split_pdf_text
from genAi.embeddings.pdf_embeddings import EmbeddingModel
from genAi.vectorStore.faiss_store import save_pdf_embeddings


def process_pdf(pdf_path):

    # Step 1: Extract PDF text
    pages = extract_pdf_text(pdf_path)
    print("\nPDF text extracted!")

    # Step 2: Split into page-wise chunks
    chunks = split_pdf_text(pages)
    print("Total PDF chunks:", len(chunks))

    # Step 3: Generate embeddings
    embedding_model = EmbeddingModel()

    texts = [chunk["text"] for chunk in chunks]
    embeddings = embedding_model.generate_embeddings(texts)

    print("PDF embedding shape:", embeddings.shape)

    # Step 4: Store in Redis
    save_pdf_embeddings(embeddings, chunks)

    print("PDF processing completed!")

    # Return chunks and model for retrieval
    return chunks, embedding_model
