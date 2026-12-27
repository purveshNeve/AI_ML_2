
import os
import json

from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not found. Check your .env file in the project root."
    )


class FactExtractor:

    def __init__(self, model="gemini-3.5-flash-lite"):
        self.client = genai.Client(api_key=API_KEY)
        self.model = model

    def _generate_json(self, prompt):
        """Call Gemini and parse its JSON response."""

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0
            )
        )

        if not response.text:
            raise ValueError("Gemini returned an empty response.")

        try:
            return json.loads(response.text)
        except json.JSONDecodeError as error:
            print("Gemini returned invalid JSON:")
            print(response.text)
            raise error

    def extract_pdf_facts(self, pages):
        """
        Extract factual claims from PDF pages.

        Expected input:
        [
            {"page": 1, "text": "..."},
            {"page": 2, "text": "..."}
        ]
        """

        all_facts = []

        for page_data in pages:

            page_number = page_data.get(
                "page",
                page_data.get("page_number", 1)
            )

            page_text = page_data.get(
                "text",
                page_data.get("content", "")
            )

            if not page_text.strip():
                continue

            print(f"Extracting facts from PDF page {page_number}...")

            prompt = f"""
You are an information extraction system.

Extract every explicit factual claim from the PDF text below.

Rules:
1. Extract individual facts, not entire paragraphs.
2. Do not invent facts or make assumptions.
3. Preserve exact numerical values and units.
4. Preserve negations such as "no penalty", "not required",
   "does not apply", and "never".
5. Preserve conditions and qualifications.
6. Extract non-numerical facts too.
7. Ignore headings, introductions, opinions, and irrelevant filler.
8. Give the same attribute name to facts that describe the
   same concept.
9. Use concise snake_case attribute names.
10. If a fact has no numerical value, use null for numeric_value.
11. Keep the original meaning in statement.

PDF PAGE NUMBER: {page_number}

PDF TEXT:
{page_text}

Return a JSON object with a "facts" array.

Each fact must contain:
- attribute: normalized snake_case name
- subject: entity the fact refers to
- value: extracted value as a string
- numeric_value: number if applicable, otherwise null
- unit: unit if applicable, otherwise null
- condition: condition or qualification, otherwise null
- polarity: "positive", "negative", or "neutral"
- statement: concise standalone factual statement
"""

            result = self._generate_json(prompt)

            for fact in result.get("facts", []):

                fact["source"] = "pdf"
                fact["page"] = page_number
                fact["start_time"] = None
                fact["end_time"] = None

                all_facts.append(fact)

        return all_facts

    def extract_audio_facts(self, audio_segments):
        """
        Extract factual claims from timestamped English audio segments.

        Expected input:
        [
            {
                "text": "...",
                "start_time": 0.0,
                "end_time": 3.2
            }
        ]
        """

        if not audio_segments:
            return []

        # Keep the original segment indexes so Gemini can identify
        # which audio segments support each extracted fact.
        indexed_segments = []

        for index, segment in enumerate(audio_segments):
            indexed_segments.append({
                "segment_index": index,
                "text": segment.get("text", ""),
                "start_time": segment.get("start_time", 0.0),
                "end_time": segment.get("end_time", 0.0)
            })

        prompt = f"""
You are an information extraction system.

Extract every explicit factual claim from this timestamped
English audio transcript.

Rules:
1. Extract individual facts, not entire sentences if they contain
   multiple independent claims.
2. Do not invent facts or make assumptions.
3. Preserve exact numerical values and units.
4. Preserve negations such as "no penalty", "not required",
   "does not apply", and "never".
5. Preserve conditions and qualifications.
6. Extract non-numerical facts too.
7. Ignore greetings, filler words, opinions, and irrelevant content.
8. Give the same attribute name to facts that describe the
   same concept.
9. Use concise snake_case attribute names.
10. Do not treat unrelated statements as facts about the same topic.
11. For each fact, provide the segment indexes that support it.
12. If a fact spans multiple segments, include all relevant indexes.
13. Use the original segment indexes; do not create new indexes.

TIMESTAMPED AUDIO SEGMENTS:
{json.dumps(indexed_segments, ensure_ascii=False)}

Return a JSON object with a "facts" array.

Each fact must contain:
- attribute: normalized snake_case name
- subject: entity the fact refers to
- value: extracted value as a string
- numeric_value: number if applicable, otherwise null
- unit: unit if applicable, otherwise null
- condition: condition or qualification, otherwise null
- polarity: "positive", "negative", or "neutral"
- statement: concise standalone factual statement
- segment_indexes: list of supporting segment indexes
"""

        print("Extracting facts from audio...")

        result = self._generate_json(prompt)

        all_facts = []

        for fact in result.get("facts", []):

            indexes = fact.get("segment_indexes", [])

            # Keep only valid segment indexes.
            valid_segments = [
                audio_segments[i]
                for i in indexes
                if isinstance(i, int) and 0 <= i < len(audio_segments)
            ]

            if valid_segments:
                start_time = min(
                    segment.get("start_time", 0.0)
                    for segment in valid_segments
                )
                end_time = max(
                    segment.get("end_time", 0.0)
                    for segment in valid_segments
                )
            else:
                start_time = None
                end_time = None

            fact["source"] = "audio"
            fact["page"] = None
            fact["start_time"] = start_time
            fact["end_time"] = end_time

            all_facts.append(fact)

        return all_facts
