
from process_pdf import process_pdf

from genAi.vectorStore.page_retriever import (
    retrieve_audio_for_pdf_pages
)

PDF_PATH = "sample.pdf"

# Process PDF and get its chunks
pdf_chunks, embedding_model = process_pdf(PDF_PATH)

# Retrieve relevant audio chunks for each PDF page
results = retrieve_audio_for_pdf_pages(
    pdf_chunks=pdf_chunks,
    embedding_model=embedding_model,
    top_k=5
)

# Display results
for page_number, matches in sorted(results.items()):

    print("\n" + "=" * 80)
    print(f"PDF PAGE: {page_number}")
    print("=" * 80)

    if not matches:
        print("No audio matches found.")
        continue

    for i, match in enumerate(matches, start=1):

        print(f"\nMATCH {i}")

        print("PDF statement:")
        print(match["pdf_text"])

        print("\nAudio statement:")
        print(match["text"])

        print("\nSimilarity:", round(match["similarity"], 4))

        print(
            "Audio timestamp:",
            match.get("start_time"),
            "to",
            match.get("end_time"),
            "seconds"
        )

        print("-" * 60)