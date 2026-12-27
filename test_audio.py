
from genAi.audio.transcriber import AudioTranscriber

from genAi.text_splitter.splitter import split_audio_text
from genAi.embeddings.pdf_embeddings import EmbeddingModel
from genAi.vectorStore.faiss_store import save_audio_embeddings


# Initialize Whisper
transcriber = AudioTranscriber(model_size="base")


# Audio file
audio_path = "genAi/data/sample_audio.wav"

# Ask user for language
print("\nSupported language codes:")
print("Hindi    : hi")
print("Marathi  : mr")
print("Gujarati : gu")
print("English  : en")
print("Tamil    : ta")
print("Telugu   : te")

language = input("\nEnter audio language code: ").strip().lower()


# Transcribe and translate
result = transcriber.transcribe_audio(
    audio_path,
    language
)


# Print original transcript
print("\n================================")
print("ORIGINAL LANGUAGE TRANSCRIPT")
print("================================")

print("Language:", result["language"])
print(result["original_transcript"])


# Print English translationhi
print("\n================================")
print("ENGLISH TRANSLATION")
print("================================")

print(result["english_transcript"])



# STEP 1: Split transcript into chunks
audio_chunks = split_audio_text(
    result["audio_segments"]
)

print("\nAUDIO CHUNKS:")
for chunk in audio_chunks:
    print(chunk)

# STEP 3: Extract text from chunks
audio_texts = [chunk["text"] for chunk in audio_chunks]

# STEP 4: Generate embeddings
embedding_model = EmbeddingModel()

audio_embeddings = embedding_model.generate_embeddings(audio_texts)

print("\nAudio embedding shape:", audio_embeddings.shape)

# STEP 5: Store embeddings in FAISS
save_audio_embeddings(audio_embeddings, audio_chunks)

print("\nAudio processing completed successfully!")
