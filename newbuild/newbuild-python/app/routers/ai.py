import logging
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from app.providers.openai_provider import OpenAIProvider

logger = logging.getLogger(__name__)
router = APIRouter(tags=["AI LLM"])

_provider = OpenAIProvider()

class AiChatRequest(BaseModel):
    modelCode: str
    apiEndpoint: str
    apiKey: str
    provider: str = "openai"
    systemPrompt: str = ""
    userMessage: str = ""
    messages: Optional[List[Dict[str, Any]]] = None
    config: Optional[dict] = None

class AiChatResponse(BaseModel):
    code: int = 200
    msg: str = "success"
    data: str = ""

def _build_messages(request: AiChatRequest) -> list[dict]:
    logger.info("build messages from request: %s", request.messages)
    if request.messages:
        return list(request.messages)
    msgs: list[dict] = []
    if request.systemPrompt:
        msgs.append({"role": "system", "content": request.systemPrompt})
    msgs.append({"role": "user", "content": request.userMessage})
    return msgs

def _build_extra_headers(provider: str, config: dict | None) -> dict[str, str]:
    config = config or {}
    headers = dict(config.get("extra_headers") or {})
    if provider == "openrouter":
        referer = config.get("http_referer") or config.get("site_url")
        title = config.get("x_openrouter_title") or config.get("app_name")
        if referer:
            headers.setdefault("HTTP-Referer", str(referer))
        if title:
            headers.setdefault("X-OpenRouter-Title", str(title))
    return headers

# 下面的 response_model=AiChatResponse表示返回的响应模型为AiChatResponse
@router.post("/ai/chat", response_model=AiChatResponse)
async def ai_chat(request: AiChatRequest):
    config = request.config or {}
    extra = {
        "api_key": request.apiKey,
        "base_url": request.apiEndpoint,
        "extra_headers": _build_extra_headers(request.provider, config),
    }
    try:
        from app.core.provider_base import LLMMessage
        messages = [LLMMessage(role=m["role"], content=m["content"]) for m in _build_messages(request)]
        resp = await _provider.chat(
            model=request.modelCode,
            messages=messages,
            temperature=config.get("temperature", 0.7),
            max_tokens=config.get("max_tokens", config.get("maxTokens", 2048)),
            extra=extra,
        )
        return AiChatResponse(code=200, data=resp.content)
    except Exception as e:
        logger.exception("AI chat error model=%s", request.modelCode)
        return AiChatResponse(code=500, msg=f"AI call failed: {e}", data="")

@router.post("/ai/testConnection", response_model=AiChatResponse)
async def ai_test_connection(request: AiChatRequest):
    extra = {
        "api_key": request.apiKey,
        "base_url": request.apiEndpoint,
        "extra_headers": _build_extra_headers(request.provider, request.config),
    }
    try:
        from app.core.provider_base import LLMMessage
        resp = await _provider.chat(
            model=request.modelCode,
            messages=[LLMMessage(role="user", content="Please reply with one short sentence.")],
            max_tokens=50,
            extra=extra,
        )
        return AiChatResponse(code=200, data=f"Model reachable: {resp.content}")
    except Exception as e:
        logger.exception("Test connection failed model=%s", request.modelCode)
        return AiChatResponse(code=500, msg=f"Connection failed: {e}", data="")