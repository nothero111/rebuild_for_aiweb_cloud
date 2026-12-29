# 定义消息传递的类
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

@dataclass
class LLMMessage:
    role: str
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list) #请求的工具
    tool_call_id: str | None = None #工具调用id
    reasoning: str = "" #思考过程

@dataclass
class LLMResponse:
#     content	模型生成的文本（可能为空——比如模型决定调工具而不是回答）
# tool_calls	如果模型要调工具，这里有内容；否则空
# reasoning	推理模型的思考过程
# finish_reason	为什么结束："stop"（正常说完）/ "length"（超长度）/ "tool_calls"（要调工具）
# usage	token 消耗统计：{"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}
    content: str
    tool_calls: list[dict] = field(default_factory=list)
    reasoning: str = ""
    finish_reason: str = ""
    usage: dict[str, int] = field(default_factory=dict)

@dataclass
class LLMStreamChunk:
    content_delta: str = "" #文本片段
    reasoning_delta: str = "" #思考片段
    tool_call_deltas: list[dict] = field(default_factory=list)
    finish_reason: str | None = None

class LLMProvider(ABC):
    """LLM 供应商抽象，屏蔽不同平台差异"""

    @abstractmethod
    async def chat(
        self,
        model: str,
        messages: list[LLMMessage],
        tools: list[dict] | None = None,
        tool_choice: str | dict = "auto",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        extra: dict[str, Any] | None = None,
    ) -> LLMResponse: ...

    @abstractmethod
    async def stream_chat(
        self,
        model: str,
        messages: list[LLMMessage],
        tools: list[dict] | None = None,
        tool_choice: str | dict = "auto",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        extra: dict[str, Any] | None = None,
    ) -> AsyncIterator[LLMStreamChunk]: ...