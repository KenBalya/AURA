from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple, Union


@dataclass
class ChatRequest:
    model: str
    messages: List[Dict[str, Any]]
    temperature: float = 0.0
    max_tokens: Optional[int] = None
    response_format: Optional[Dict[str, Any]] = None
    extra_body: Dict[str, Any] = field(default_factory=dict)
    extra_headers: Dict[str, str] = field(default_factory=dict)
    plugins: Optional[List[Dict[str, Any]]] = None
    timeout: Optional[Tuple[int, int]] = None
    max_retries: int = 1


@dataclass
class ChatResponse:
    content: str
    raw: Any = None


class ChatInvoker(Protocol):
    def invoke(self, request: ChatRequest) -> ChatResponse:
        ...


@dataclass
class AudioArtifact:
    path: str
    temporary: bool = True


class AudioExtractor(Protocol):
    def extract(self, video_path: str) -> AudioArtifact:
        ...


class GraphStore(Protocol):
    def query(self, cypher: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        ...

    def close(self) -> None:
        ...
