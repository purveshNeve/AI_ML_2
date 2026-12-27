from faster_whisper import WhisperModel

class AudioTranscriber:
    def __init__(self, model_size="small"):
        self.model = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8"
        )
    def transcribe_audio(self, audio_path, language):

        prompt = None

# Language-specific prompts
        if language == "hi":
            prompt = "यह हिंदी भाषा है। कृपया हिंदी को देवनागरी लिपि में लिखें।"

        elif language == "mr":
            prompt = "ही मराठी भाषा आहे. कृपया मराठी मजकूर देवनागरी लिपीत लिहा."

        elif language == "gu":
            prompt = "આ ગુજરાતી ભાષા છે. કૃપા કરીને ગુજરાતી ભાષામાં જ લખો."

        elif language == "en":
            prompt = "This is English audio. Please transcribe accurately in English."

        elif language == "ta":
            prompt = "இது தமிழ் மொழி. தயவுசெய்து தமிழில் எழுதவும்."

        elif language == "te":
            prompt = "ఇది తెలుగు భాష. దయచేసి తెలుగులోనే రాయండి."

        elif language == "bn":
            prompt = "এটি বাংলা ভাষা। অনুগ্রহ করে বাংলা লিপিতে লিখুন।"

        elif language == "pa":
            prompt = "ਇਹ ਪੰਜਾਬੀ ਭਾਸ਼ਾ ਹੈ। ਕਿਰਪਾ ਕਰਕੇ ਗੁਰਮੁਖੀ ਲਿਪੀ ਵਿੱਚ ਲਿਖੋ।"

        elif language == "ur":
            prompt = "یہ اردو زبان ہے۔ براہ کرم اردو رسم الخط میں لکھیں۔"

        elif language == "kn":
            prompt = "ಇದು ಕನ್ನಡ ಭಾಷೆ. ದಯವಿಟ್ಟು ಕನ್ನಡ ಲಿಪಿಯಲ್ಲಿ ಬರೆಯಿರಿ."

        elif language == "ml":
            prompt = "ഇത് മലയാളം ഭാഷയാണ്. ദയവായി മലയാള ലിപിയിൽ എഴുതുക."

        elif language == "or":
            prompt = "ଏହା ଓଡ଼ିଆ ଭାଷା। ଦୟାକରି ଓଡ଼ିଆ ଲିପିରେ ଲେଖନ୍ତୁ।"

        elif language == "as":
            prompt = "এইটো অসমীয়া ভাষা। অনুগ্ৰহ কৰি অসমীয়া লিপিত লিখক।"

        else:
            prompt = None
        # Original language transcription
        original_segments, original_info = self.model.transcribe(
            audio_path,
            task="transcribe",
            language=language,
            initial_prompt=prompt,
            beam_size=5,
            temperature=0.0
        )

        original_segments = list(original_segments)

        original_transcript = " ".join(
            segment.text.strip()
            for segment in original_segments
        )

        # English translation
        english_segments, english_info = self.model.transcribe(
            audio_path,
            task="translate",
            language=language,
            beam_size=5,
            temperature=0.0
        )

        english_segments = list(english_segments)

        english_transcript = " ".join(
            segment.text.strip()
            for segment in english_segments
        )

        timestamped_segments = []

        for segment in english_segments:
            timestamped_segments.append({
                "text": segment.text.strip(),
                "start_time": round(segment.start, 2),
                "end_time": round(segment.end, 2)
            })

        return {
            "language": original_info.language,
            "original_transcript": original_transcript,
            "english_transcript": english_transcript,
            "audio_segments": timestamped_segments
        }

