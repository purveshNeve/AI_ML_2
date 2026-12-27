import json

from genAi.loader.document_loder import extract_pdf_text
from genAi.audio.transcriber import AudioTranscriber
from genAi.fact_extractor.fact_extractor import FactExtractor

# ---------------------------------
# FILE PATHS
# ---------------------------------

PDF_PATH = "sample.pdf"
AUDIO_PATH = "genAi/data/sample_audio.wav"


# ---------------------------------
# STEP 1: EXTRACT PDF TEXT
# ---------------------------------

print("\n========== PDF PROCESSING ==========")

pages = extract_pdf_text(PDF_PATH)

print("PDF pages extracted:", len(pages))


# ---------------------------------
# STEP 2: TRANSCRIBE AUDIO
# ---------------------------------

print("\n========== AUDIO TRANSCRIPTION ==========")

transcriber = AudioTranscriber(model_size="base")

language = input(
    "Enter audio language code (en/hi/mr/gu etc.): "
).strip().lower()

audio_result = transcriber.transcribe_audio(
    AUDIO_PATH,
    language
)

audio_segments = audio_result["audio_segments"]

print("Audio segments:", len(audio_segments))


# ---------------------------------
# STEP 3: INITIALIZE GEMINI
# ---------------------------------

print("\n========== FACT EXTRACTION ==========")

extractor = FactExtractor()


# ---------------------------------
# STEP 4: EXTRACT PDF FACTS
# ---------------------------------

pdf_facts = extractor.extract_pdf_facts(pages)


# ---------------------------------
# STEP 5: EXTRACT AUDIO FACTS
# ---------------------------------

audio_facts = extractor.extract_audio_facts(audio_segments)


# ---------------------------------
# STEP 6: DISPLAY RESULTS
# ---------------------------------

print("\n========== PDF FACTS ==========")

for fact in pdf_facts:
    print(json.dumps(fact, indent=4, ensure_ascii=False))


print("\n========== AUDIO FACTS ==========")

for fact in audio_facts:
    print(json.dumps(fact, indent=4, ensure_ascii=False))


# ---------------------------------
# STEP 7: SAVE RESULTS
# ---------------------------------

with open("pdf_facts.json", "w", encoding="utf-8") as file:
    json.dump(pdf_facts, file, indent=4, ensure_ascii=False)

with open("audio_facts.json", "w", encoding="utf-8") as file:
    json.dump(audio_facts, file, indent=4, ensure_ascii=False)


print("\nFact extraction completed!")
print("Saved: pdf_facts.json")
print("Saved: audio_facts.json")
