import json
import logging
from typing import Any, AsyncIterator
from openai import AsyncOpenAI
import httpx
from app.core.provider_base import LLMProvider, LLMMessage, LLMResponse, LLMStreamChunk

logger = logging.getLogger(__name__)

class OpenAIProvider(LLMProvider):
    """OpenAI 兼容供应商实现，覆盖 openai/zhipu/deepseek/openrouter 等"""

    def __init__(self, timeout: float = 60.0):
        self._timeout = httpx.Timeout(timeout, connect=5.0)

    def _build_client(self, api_key: str, base_url: str, extra_headers: dict | None = None) -> AsyncOpenAI:
        return AsyncOpenAI(api_key=api_key, base_url=base_url, default_headers=extra_headers or None, timeout=self._timeout)

    def _to_sdk_messages(self, messages: list[LLMMessage]) -> list[dict]:
        result = []
        for m in messages:
            item: dict = {"role": m.role, "content": m.content}
            if m.tool_calls:
                item["tool_calls"] = m.tool_calls
            if m.tool_call_id:
                item["tool_call_id"] = m.tool_call_id
            result.append(item)
        return result

    """解析 OpenAI 消息中的 tool_calls 字段
    """
    def _parse_tool_calls(self, sdk_message) -> list[dict]:
        if not sdk_message.tool_calls:
            return []
        return [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in sdk_message.tool_calls
        ]

    async def chat(
        self, model: str, messages: list[LLMMessage],
        tools: list[dict] | None = None, tool_choice: str | dict = "auto",
        temperature: float = 0.7, max_tokens: int = 2048,
        extra: dict[str, Any] | None = None,
    ) -> LLMResponse:
        extra = extra or {}
        api_key = extra.get("api_key", "")
        base_url = extra.get("base_url", "")
        extra_headers = extra.get("extra_headers")
        client = self._build_client(api_key, base_url, extra_headers)

        params: dict[str, Any] = {
            "model": model,
            "messages": self._to_sdk_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            params["tools"] = tools
            params["tool_choice"] = tool_choice
        if extra.get("enable_thinking"):
            params["extra_body"] = {"enable_thinking": True}

        try:
            completion = await client.chat.completions.create(**params)
            choice = completion.choices[0]
            msg = choice.message
            usage = {}
            if completion.usage:
                usage = {"prompt_tokens": completion.usage.prompt_tokens, "completion_tokens": completion.usage.completion_tokens}
            return LLMResponse(
                content=msg.content or "",
                tool_calls=self._parse_tool_calls(msg),
                finish_reason=choice.finish_reason or "",
                usage=usage,
            )
        except Exception:
            logger.exception("LLM 异步调用失败 model=%s", model)
            raise

    async def stream_chat(
        self, model: str, messages: list[LLMMessage],
        tools: list[dict] | None = None, tool_choice: str | dict = "auto",
        temperature: float = 0.7, max_tokens: int = 2048,
        extra: dict[str, Any] | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        extra = extra or {}
        api_key = extra.get("api_key", "")
        base_url = extra.get("base_url", "")
        extra_headers = extra.get("extra_headers")
        client = self._build_client(api_key, base_url, extra_headers)

        params: dict[str, Any] = {
            "model": model,
            "messages": self._to_sdk_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if tools:
            params["tools"] = tools
            params["tool_choice"] = tool_choice
        if extra.get("enable_thinking"):
            params["extra_body"] = {"enable_thinking": True}

        stream = await client.chat.completions.create(**params)
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            finish_reason = chunk.choices[0].finish_reason

            reasoning = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
            tool_call_deltas = []
            if delta.tool_calls:
                for tc in delta.tool_calls:
                    tool_call_deltas.append({
                        "index": tc.index,
                        "id": tc.id or "",
                        "name": tc.function.name if tc.function else "",
                        "arguments": tc.function.arguments if tc.function else "",
                    })

            yield LLMStreamChunk(
                content_delta=delta.content or "",
                reasoning_delta=reasoning or "",
                tool_call_deltas=tool_call_deltas,
                finish_reason=finish_reason,
            )