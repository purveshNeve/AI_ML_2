
from genAi.vectorStore.faiss_store import search_similar_chunks

def retrieve_audio_for_pdf_pages(
    pdf_chunks,
    embedding_model,
    top_k=5
):

    if not pdf_chunks:
        return {}

    # Generate embeddings for all PDF chunks together
    pdf_texts = [
        chunk["text"] for chunk in pdf_chunks
    ]

    pdf_embeddings = embedding_model.generate_embeddings(
        pdf_texts
    )

    # Store audio matches page-wise
    page_results = {}

    # Track audio chunks already found for each page
    seen_chunks = {}

    for pdf_chunk, pdf_embedding in zip(
        pdf_chunks,
        pdf_embeddings
    ):

        page_number = pdf_chunk["page"]

        if page_number not in page_results:
            page_results[page_number] = []
            seen_chunks[page_number] = {}

        # Search the AUDIO index in Redis
        audio_matches = search_similar_chunks(
            query_embedding=pdf_embedding,
            top_k=top_k,
            source="audio"
        )

        # Associate matches with this PDF page
        for match in audio_matches:

            audio_id = match["chunk_id"]

            match["pdf_text"] = pdf_chunk["text"]

            # Avoid storing duplicate audio chunks
            if audio_id not in seen_chunks[page_number]:

                seen_chunks[page_number][audio_id] = match

            else:

                # Keep the strongest match
                existing = seen_chunks[page_number][audio_id]

                if match["similarity"] > existing["similarity"]:

                    seen_chunks[page_number][audio_id] = match

    # Prepare final page-wise results
    for page_number in page_results:

        page_results[page_number] = sorted(
            seen_chunks[page_number].values(),
            key=lambda x: x["similarity"],
            reverse=True
        )

    return page_results
