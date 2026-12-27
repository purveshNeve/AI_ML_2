
import json

from genAi.embeddings.pdf_embeddings import EmbeddingModel
from genAi.vectorStore.fact_store import (
    redis_client,
    create_fact_index,
    save_facts,
    get_all_facts
)


# -----------------------------------------
# STEP 1: CHECK REDIS CONNECTION
# -----------------------------------------

print("\n========== REDIS CONNECTION ==========")

try:
    print("Redis connected:", redis_client.ping())

except Exception as error:
    print("Redis connection failed:", error)
    raise


# -----------------------------------------
# STEP 2: LOAD EXTRACTED FACTS
# -----------------------------------------

with open("pdf_facts.json", "r", encoding="utf-8") as file:
    pdf_facts = json.load(file)

with open("audio_facts.json", "r", encoding="utf-8") as file:
    audio_facts = json.load(file)

print("\nPDF facts:", len(pdf_facts))
print("Audio facts:", len(audio_facts))


# -----------------------------------------
# STEP 3: INITIALIZE EMBEDDING MODEL
# -----------------------------------------

embedding_model = EmbeddingModel()


# -----------------------------------------
# STEP 4: CREATE REDIS INDEX
# -----------------------------------------

create_fact_index()


# -----------------------------------------
# STEP 5: GENERATE PDF FACT EMBEDDINGS
# -----------------------------------------

pdf_texts = [
    fact["statement"]
    for fact in pdf_facts
]

pdf_embeddings = embedding_model.generate_embeddings(
    pdf_texts
)

print("\nPDF embedding shape:", pdf_embeddings.shape)


# -----------------------------------------
# STEP 6: GENERATE AUDIO FACT EMBEDDINGS
# -----------------------------------------

audio_texts = [
    fact["statement"]
    for fact in audio_facts
]

audio_embeddings = embedding_model.generate_embeddings(
    audio_texts
)

print("Audio embedding shape:", audio_embeddings.shape)


# -----------------------------------------
# STEP 7: SAVE FACTS TO REDIS
# -----------------------------------------

save_facts(
    facts=pdf_facts,
    embeddings=pdf_embeddings,
    source="pdf"
)

save_facts(
    facts=audio_facts,
    embeddings=audio_embeddings,
    source="audio"
)


# -----------------------------------------
# STEP 8: VERIFY STORED FACTS
# -----------------------------------------

print("\n========== STORED PDF FACTS ==========")

stored_pdf = get_all_facts(source="pdf")

for fact in stored_pdf:
    print(
        fact.get("attribute"),
        "|",
        fact.get("statement"),
        "| Page:",
        fact.get("page")
    )


print("\n========== STORED AUDIO FACTS ==========")

stored_audio = get_all_facts(source="audio")

for fact in stored_audio:
    print(
        fact.get("attribute"),
        "|",
        fact.get("statement"),
        "| Timestamp:",
        fact.get("start_time"),
        "-",
        fact.get("end_time")
    )


print("\nFact storage in Redis completed!")
