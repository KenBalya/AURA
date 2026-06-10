from __future__ import annotations

from typing import List, Optional

from aura.core.config import DEFAULT_KEYWORDS


class WhisperPromptBuilder:
    def __init__(self, keywords: Optional[List[str]] = None):
        self.keywords = keywords or list(DEFAULT_KEYWORDS)

    def build(self, filename: str, keywords: Optional[List[str]] = None) -> str:
        keywords = keywords or self.keywords
        return (
            f"Context: The following audio is from the file '{filename}'. "
            "It contains domain-specific terminology related to Djarum Tobacco and the Protos 1-8 machine. "
            "Ensure accurate transcription of technical terms, machine parts, buttons, switches, and maintenance terminology. "
            "Important keywords: "
            + ", ".join(keywords)
        )


def build_whisper_prompt(filename: str, keywords: Optional[List[str]] = None) -> str:
    return WhisperPromptBuilder(keywords=keywords).build(filename, keywords=keywords)
