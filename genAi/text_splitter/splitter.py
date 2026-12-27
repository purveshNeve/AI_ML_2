from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_pdf_text(pages):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = []
    for page in pages:
        page_chunks = splitter.split_text(page["text"])
        for chunk in page_chunks:
            chunks.append({
                "page": page["page"],
                "text": chunk
            })
    return chunks

def split_audio_text(audio_segments):

    chunks = []

    current_text = []
    current_start = None
    current_end = None

    chunk_size = 500

    for segment in audio_segments:

        text = segment["text"]

        if not text:
            continue

        if current_start is None:
            current_start = segment["start_time"]

        # If adding this segment exceeds the chunk size,
        # save the current chunk first.
        if current_text and len(" ".join(current_text + [text])) > chunk_size:

            chunks.append({
                "chunk_id": len(chunks),
                "source": "audio",
                "text": " ".join(current_text),
                "start_time": current_start,
                "end_time": current_end
            })

            current_text = []
            current_start = segment["start_time"]

        current_text.append(text)
        current_end = segment["end_time"]

    # Save the final remaining chunk
    if current_text:

        chunks.append({
            "chunk_id": len(chunks),
            "source": "audio",
            "text": " ".join(current_text),
            "start_time": current_start,
            "end_time": current_end
        })

    return chunks
