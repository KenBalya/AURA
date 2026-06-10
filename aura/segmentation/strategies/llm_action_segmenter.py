from __future__ import annotations

from typing import Any, Dict

from aura.core.contracts import ChatInvoker, ChatRequest
from aura.core.json_utils import extract_json_object
from aura.llm.strategies.openrouter_chat import OpenRouterChatInvoker
from aura.segmentation.prompt_builder import SegmentationPromptBuilder

SEGMENTATION_MODEL = "qwen/qwen3-235b-a22b-2507"


class LLMActionSegmentationStrategy:
    def __init__(
        self,
        *,
        invoker: ChatInvoker | None = None,
        prompt_builder: SegmentationPromptBuilder | None = None,
        model: str = SEGMENTATION_MODEL,
        max_retries: int = 3,
    ):
        self.invoker = invoker or OpenRouterChatInvoker()
        self.prompt_builder = prompt_builder or SegmentationPromptBuilder()
        self.model = model
        self.max_retries = max_retries

    def segment_time_ranges(
        self,
        *,
        video_name: str,
        duration_seconds: float,
        word_timeline: str,
        model: str | None = None,
        max_token = 4096
    ) -> Dict[str, Any]:
        messages = self.prompt_builder.build_messages(
            video_name=video_name,
            duration_seconds=duration_seconds,
            word_timeline=word_timeline,
        )
        response = self.invoker.invoke(ChatRequest(
            model=model or self.model,
            messages=messages,
            temperature=0,
            max_tokens=max_token,
            response_format={"type": "json_object"},
            plugins=[{"id": "response-healing"}],
            timeout=(30, 300),
            max_retries=self.max_retries,
        ))
        return extract_json_object(response.content)


def call_openrouter_for_time_segments(
    *,
    video_name: str,
    duration_seconds: float,
    word_timeline: str,
    model: str = SEGMENTATION_MODEL,
    max_retries: int = 3,
) -> Dict[str, Any]:
    return LLMActionSegmentationStrategy(max_retries=max_retries).segment_time_ranges(
        video_name=video_name,
        duration_seconds=duration_seconds,
        word_timeline=word_timeline,
        model=model,
    )
