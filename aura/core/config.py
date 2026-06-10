from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


def load_dotenv_if_available() -> None:
    """Load .env like the original experimental scripts, without making python-dotenv mandatory."""
    try:
        from dotenv import load_dotenv
    except Exception:
        return
    load_dotenv()


@dataclass
class OpenRouterConfig:
    api_key: Optional[str] = None
    base_url: str = "https://openrouter.ai/api/v1"
    site_url: str = ""
    site_name: str = ""
    default_timeout: Tuple[int, int] = (30, 300)

    @classmethod
    def from_env(cls) -> "OpenRouterConfig":
        load_dotenv_if_available()
        return cls(
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            site_url=os.getenv("YOUR_SITE_URL", "").strip(),
            site_name=os.getenv("YOUR_SITE_NAME", "").strip(),
        )


@dataclass
class OpenAIConfig:
    api_key: Optional[str] = None

    @classmethod
    def from_env(cls) -> "OpenAIConfig":
        load_dotenv_if_available()
        return cls(api_key=os.getenv("OPENAI_API_KEY"))


@dataclass
class GraphConfig:
    uri: str = "bolt://127.0.0.1:7687"
    username: str = "neo4j"
    password: str = "YOUR_PASSWORD"
    database: str = "YOUR_DATABASE"

    @classmethod
    def from_env(cls) -> "GraphConfig":
        load_dotenv_if_available()
        return cls(
            uri=os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687"),
            username=os.getenv("NEO4J_USERNAME", "neo4j"),
            password=os.getenv("NEO4J_PASSWORD", "YOUR_PASSWORD"),
            database=os.getenv("NEO4J_DATABASE", "YOUR_DATABASE"),
        )


@dataclass
class ModelConfig:
    ir_resolver_model: str = "qwen/qwen3-235b-a22b-2507"
    generation_model: str = "meta-llama/llama-4-maverick"
    segmentation_model: str = "qwen/qwen3-235b-a22b-2507"
    kg_generation_model: str = "google/gemini-2.5-flash-lite"
    whisper_model: str = "whisper-1"


DEFAULT_KEYWORDS = [
"",
]


@dataclass
class TranscriptionConfig:
    language: str = "id"
    sample_rate: int = 16000
    channels: int = 1
    keywords: List[str] = field(default_factory=lambda: list(DEFAULT_KEYWORDS))


@dataclass
class AuraConfig:
    openrouter: OpenRouterConfig = field(default_factory=OpenRouterConfig.from_env)
    openai: OpenAIConfig = field(default_factory=OpenAIConfig.from_env)
    graph: GraphConfig = field(default_factory=GraphConfig.from_env)
    models: ModelConfig = field(default_factory=ModelConfig)
    transcription: TranscriptionConfig = field(default_factory=TranscriptionConfig)

    @classmethod
    def from_env(cls) -> "AuraConfig":
        load_dotenv_if_available()
        return cls()
