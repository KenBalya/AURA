from __future__ import annotations

from typing import Optional

from aura.core.config import OpenAIConfig
from aura.core.contracts import ChatRequest, ChatResponse
from aura.core.exceptions import ConfigurationError


class OpenAIChatInvoker:
    def __init__(self, config: Optional[OpenAIConfig] = None, *, api_key: Optional[str] = None):
        self.config = config or OpenAIConfig.from_env()
        if api_key is not None:
            self.config.api_key = api_key
        if not self.config.api_key:
            raise ConfigurationError("OPENAI_API_KEY is not set.")
        from openai import OpenAI
        self.client = OpenAI(api_key=self.config.api_key)

    def invoke(self, request: ChatRequest) -> ChatResponse:
        kwargs = {
            "model": request.model,
            "messages": request.messages,
            "temperature": request.temperature,
        }
        if request.max_tokens is not None:
            kwargs["max_tokens"] = request.max_tokens
        if request.response_format is not None:
            kwargs["response_format"] = request.response_format
        if request.extra_body:
            kwargs["extra_body"] = request.extra_body

        response = self.client.chat.completions.create(**kwargs)
        return ChatResponse(content=response.choices[0].message.content, raw=response)
