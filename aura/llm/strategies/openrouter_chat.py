from __future__ import annotations

import json
from typing import Any, Dict, Optional

from openai import OpenAI

from aura.core.config import OpenRouterConfig
from aura.core.contracts import ChatRequest, ChatResponse
from aura.core.exceptions import ConfigurationError, LLMInvocationError


def _extract_message_content_from_openai_response(response: Any) -> str:
    try:
        content = response.choices[0].message.content
    except Exception as e:
        raw = response.model_dump() if hasattr(response, "model_dump") else response
        raise LLMInvocationError(
            "OpenRouter/OpenAI response has no choices[0].message.content:\n"
            + json.dumps(raw, ensure_ascii=False, indent=2, default=str)[:3000]
        ) from e

    if content is None:
        raw = response.model_dump() if hasattr(response, "model_dump") else response
        raise LLMInvocationError(
            "OpenRouter/OpenAI response message.content is None:\n"
            + json.dumps(raw, ensure_ascii=False, indent=2, default=str)[:3000]
        )

    if isinstance(content, str):
        return content

    return str(content)


class OpenRouterChatInvoker:
    """
    OpenRouter chat-completions invoker using the official OpenAI SDK.

    Still calls OpenRouter because base_url points to:
    https://openrouter.ai/api/v1
    """

    def __init__(
        self,
        config: Optional[OpenRouterConfig] = None,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.config = config or OpenRouterConfig.from_env()

        if api_key is not None:
            self.config.api_key = api_key

        if base_url is not None:
            self.config.base_url = base_url

        if not self.config.api_key:
            raise ConfigurationError("OPENROUTER_API_KEY is not set.")

        self.client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url.rstrip("/"),
            timeout=self.config.default_timeout,
            max_retries=3,
        )

    def _extra_headers(self, request: ChatRequest) -> Dict[str, str]:
        headers: Dict[str, str] = {}

        site_url = self.config.site_url
        site_name = self.config.site_name

        if site_url and site_url != "<YOUR_SITE_URL>":
            headers["HTTP-Referer"] = site_url

        if site_name and site_name != "<YOUR_SITE_NAME>":
            headers["X-OpenRouter-Title"] = site_name

        headers.update(request.extra_headers or {})
        return headers

    def _extra_body(self, request: ChatRequest) -> Optional[Dict[str, Any]]:
        body: Dict[str, Any] = {}

        if request.plugins is not None:
            body["plugins"] = request.plugins

        if request.extra_body:
            body.update(request.extra_body)

        return body or None

    def invoke(self, request: ChatRequest) -> ChatResponse:
        max_retries = max(1, int(request.max_retries or 3))
        timeout = request.timeout or self.config.default_timeout

        kwargs: Dict[str, Any] = {
            "model": request.model,
            "messages": request.messages,
            "temperature": request.temperature,
        }

        if request.max_tokens is not None:
            kwargs["max_tokens"] = request.max_tokens

        if request.response_format is not None:
            kwargs["response_format"] = request.response_format

        extra_headers = self._extra_headers(request)
        extra_body = self._extra_body(request)

        if extra_headers:
            kwargs["extra_headers"] = extra_headers

        if extra_body:
            kwargs["extra_body"] = extra_body

        try:
            response = self.client.with_options(
                timeout=timeout,
                max_retries=max_retries,
            ).chat.completions.create(**kwargs)

            content = _extract_message_content_from_openai_response(response)

            raw = (
                response.model_dump()
                if hasattr(response, "model_dump")
                else response
            )

            return ChatResponse(
                content=content,
                raw=raw,
            )

        except Exception as e:
            raise LLMInvocationError(
                "OpenRouter call via OpenAI SDK failed.\n"
                f"model: {request.model}\n"
                f"error_type: {type(e).__name__}\n"
                f"error:\n{str(e)[:3000]}"
            ) from e