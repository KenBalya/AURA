from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from aura.core.config import OpenAIConfig
from aura.core.exceptions import ConfigurationError
from aura.transcription.prompt_builder import WhisperPromptBuilder


def openai_object_to_dict(obj: Any) -> Dict[str, Any]:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, dict):
        return obj
    return json.loads(obj.model_dump_json())


def normalize_word_timestamps(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    words = []

    if isinstance(result.get("words"), list):
        for w in result["words"]:
            if "word" in w and "start" in w and "end" in w:
                words.append({
                    "word": w["word"],
                    "start": float(w["start"]),
                    "end": float(w["end"]),
                })

    if not words and isinstance(result.get("segments"), list):
        for seg in result["segments"]:
            for w in seg.get("words", []) or []:
                if "word" in w and "start" in w and "end" in w:
                    words.append({
                        "word": w["word"],
                        "start": float(w["start"]),
                        "end": float(w["end"]),
                    })

    return words


class OpenAIWhisperTranscriptionStrategy:
    def __init__(self, config: Optional[OpenAIConfig] = None, *, api_key: Optional[str] = None, prompt_builder: Optional[WhisperPromptBuilder] = None):
        self.config = config or OpenAIConfig.from_env()
        if api_key is not None:
            self.config.api_key = api_key
        if not self.config.api_key:
            raise ConfigurationError("OPENAI_API_KEY is not set.")
        from openai import OpenAI
        self.client = OpenAI(api_key=self.config.api_key)
        self.prompt_builder = prompt_builder or WhisperPromptBuilder()

    def transcribe_wav(
        self,
        wav_path: str,
        *,
        filename_context: str,
        model: str = "whisper-1",
        language: str = "id",
        keywords: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        prompt = self.prompt_builder.build(filename_context, keywords=keywords)

        with open(wav_path, "rb") as audio_file:
            transcription = self.client.audio.transcriptions.create(
                model=model,
                file=audio_file,
                language=language,
                prompt=prompt,
                response_format="verbose_json",
                timestamp_granularities=["word"],
                temperature=0,
            )

        return openai_object_to_dict(transcription)
