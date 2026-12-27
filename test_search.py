
from genAi.embeddings.pdf_embeddings import EmbeddingModel

from genAi.vectorStore.faiss_store import (
    search_similar_chunks
)


# Initialize embedding model
embedding_model = EmbeddingModel()


# Example audio transcript
audio_text = """
The customer can repay the loan over 15 years.
"""


# Generate embedding
audio_embedding = embedding_model.generate_embeddings(
    [audio_text]
)[0]


# Search matching PDF chunks
results = search_similar_chunks(
    query_embedding=audio_embedding,
    top_k=3,
    source="pdf"
)


# Display results
print("\nSIMILAR PDF CHUNKS")
print("=" * 60)

if not results:

    print("No matching chunks found.")

else:

    for i, result in enumerate(results, start=1):

        print(f"\nMatch {i}")

        print("PDF Text:", result["text"])

        print("Page:", result["page"])

        print(
            "Similarity:",
            round(result["similarity"], 4)
        )

        print("-" * 60)
