from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from aura.core.config import DEFAULT_KEYWORDS, OpenAIConfig, TranscriptionConfig
from aura.media.strategies.ffmpeg_audio_extractor import FFmpegAudioExtractor
from aura.transcription.strategies.openai_whisper_transcriber import (
    OpenAIWhisperTranscriptionStrategy,
    normalize_word_timestamps,
)


class VideoTranscriber:
    def __init__(
        self,
        *,
        audio_extractor: Optional[FFmpegAudioExtractor] = None,
        transcription_strategy: Optional[OpenAIWhisperTranscriptionStrategy] = None,
        config: Optional[TranscriptionConfig] = None,
    ):
        self.config = config or TranscriptionConfig()
        self.audio_extractor = audio_extractor or FFmpegAudioExtractor(
            sample_rate=self.config.sample_rate,
            channels=self.config.channels,
        )
        self.transcription_strategy = transcription_strategy

    def transcribe_video(
        self,
        video_path: str,
        *,
        output_json_path: Optional[str] = None,
        model: str = "whisper-1",
        language: Optional[str] = None,
        keywords: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        temp_audio = None
        language = language or self.config.language
        keywords = keywords or self.config.keywords

        try:
            video_path_obj = Path(video_path)
            artifact = self.audio_extractor.extract(str(video_path_obj))
            temp_audio = artifact.path if artifact.temporary else None

            transcription_strategy = self.transcription_strategy or OpenAIWhisperTranscriptionStrategy()

            raw_result = transcription_strategy.transcribe_wav(
                artifact.path,
                filename_context=video_path_obj.name,
                model=model,
                language=language,
                keywords=keywords,
            )

            word_timestamps = normalize_word_timestamps(raw_result)

            final_result = {
                "video_path": str(video_path),
                "model": model,
                "text": raw_result.get("text", ""),
                "words": word_timestamps,
                "raw_result": raw_result,
            }

            if output_json_path:
                output_path = Path(output_json_path)
                output_path.parent.mkdir(parents=True, exist_ok=True)

                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(final_result, f, ensure_ascii=False, indent=2)

            return final_result

        finally:
            if temp_audio and os.path.exists(temp_audio):
                os.remove(temp_audio)


def transcribe_wav_openai_word_level(
    wav_path: str,
    *,
    filename_context: str,
    model: str = "whisper-1",
    language: str = "id",
    keywords: Optional[List[str]] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    strategy = OpenAIWhisperTranscriptionStrategy(api_key=api_key)
    return strategy.transcribe_wav(
        wav_path,
        filename_context=filename_context,
        model=model,
        language=language,
        keywords=keywords,
    )


def transcribe_video_word_level_openai(
    video_path: str,
    *,
    output_json_path: Optional[str] = None,
    model: str = "whisper-1",
    language: str = "id",
    keywords: Optional[List[str]] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    config = TranscriptionConfig(language=language, keywords=keywords or list(DEFAULT_KEYWORDS))
    strategy = OpenAIWhisperTranscriptionStrategy(api_key=api_key)
    transcriber = VideoTranscriber(config=config, transcription_strategy=strategy)
    return transcriber.transcribe_video(
        video_path=str(video_path),
        output_json_path=output_json_path,
        model=model,
        language=language,
        keywords=keywords,
    )
