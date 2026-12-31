import logging
from typing import AsyncIterator
from app.core.provider_base import LLMProvider, LLMMessage, LLMStreamChunk
from app.core.schemas import AgentChatRequest, AgentChatResponse, ToolUsed
from app.core.tool_base import ToolContext
from app.core.tool_registry import ToolRegistry
import json

logger = logging.getLogger(__name__)

_FORBID_TOOL_ON_LAST_ITER = (
    "【系统控制】已达最大推理次数上限，禁止继续工具调用。"
    "请基于已收集的资料直接给出完整回答。"
)

class ReActAgent:
    """ReAct Agent：Thought → Action → Observation 循环"""

    def __init__(self, provider: LLMProvider, registry: ToolRegistry):
        # llm供应商
        self._provider = provider
        self._registry = registry

    async def run(self, request: AgentChatRequest) -> AgentChatResponse:
        """非流式执行"""
        messages = self._build_messages(request)
        tool_names = self._resolve_tools(request)
        tools_schema = self._registry.schemas_for(tool_names)
        context = self._build_context(request)

        tools_used: list[ToolUsed] = []
        reasoning_parts: list[str] = []

        for iteration in range(request.max_iterations):
            is_last = iteration >= request.max_iterations - 1
            call_tools = None if is_last else tools_schema
            extra_prompt = _FORBID_TOOL_ON_LAST_ITER if is_last else None

            # 给llm发送信息，获取响应
            resp = await self._provider.chat(
                model=request.model_code,
                messages=self._with_extra_system(messages, extra_prompt),
                tools=call_tools,
                temperature=request.config.get("temperature", 0.7),
                max_tokens=request.config.get("max_tokens", 2048),
                extra=self._build_extra(request),
            )
            reasoning_parts.append(f"[Iter {iteration+1}] finish={resp.finish_reason}")

            if resp.tool_calls:
                messages.append(LLMMessage(role="assistant", content=resp.content, tool_calls=resp.tool_calls))
                for tc in resp.tool_calls:
                    result = await self._invoke_tool(tc["function"]["name"], tc["function"].get("arguments", {}), context)
                    tools_used.append(ToolUsed(
                        tool=tc["function"]["name"],
                        input=result.input if hasattr(result, "input") else {},
                        output=result.output[:500],
                    ))
                    messages.append(LLMMessage(role="tool", content=result.output, tool_call_id=tc.get("id", "")))
                    reasoning_parts.append(f"  → {tc['function']['name']} → {result.output[:80]}")
            else:
                return AgentChatResponse(
                    data=resp.content,
                    iterations=iteration + 1,
                    tools_used=tools_used,
                    reasoning="\n".join(reasoning_parts),
                    finished=True,
                )

        return AgentChatResponse(
            code=200,
            msg="已达到最大迭代次数",
            data="Agent已达到最大迭代次数，未能给出最终回答。",
            iterations=request.max_iterations,
            tools_used=tools_used,
            reasoning="\n".join(reasoning_parts),
            finished=False,
        )

    async def run_stream(self, request: AgentChatRequest) -> AsyncIterator[dict]:
        """流式执行，yield SSE 事件"""
        messages = self._build_messages(request)
        tool_names = self._resolve_tools(request)
        tools_schema = self._registry.schemas_for(tool_names)
        context = self._build_context(request)
        tools_used: list[ToolUsed] = []

        for iteration in range(request.max_iterations):
            is_last = iteration >= request.max_iterations - 1
            call_tools = None if is_last else tools_schema
            extra_prompt = _FORBID_TOOL_ON_LAST_ITER if is_last else None

            accumulated_content = ""
            accumulated_tool_calls: dict[int, dict] = {}

            async for chunk in self._provider.stream_chat(
                model=request.model_code,
                messages=self._with_extra_system(messages, extra_prompt),
                tools=call_tools,
                extra=self._build_extra(request),
            ):
                if chunk.reasoning_delta and request.enable_thinking:
                    yield {"event": "thinking", "data": chunk.reasoning_delta}
                if chunk.content_delta:
                    accumulated_content += chunk.content_delta
                    yield {"event": "content", "data": chunk.content_delta}
                if chunk.tool_call_deltas:
                    for tc_delta in chunk.tool_call_deltas:
                        # idx是工具调用的序号
                        idx = tc_delta.get("index", 0)
                        if idx not in accumulated_tool_calls:
                            accumulated_tool_calls[idx] = {"id": "", "name": "", "arguments": ""}
                        accumulated_tool_calls[idx]["id"] += tc_delta.get("id", "")
                        accumulated_tool_calls[idx]["name"] += tc_delta.get("name", "")
                        accumulated_tool_calls[idx]["arguments"] += tc_delta.get("arguments", "")

            if not accumulated_tool_calls:
                yield {
                    "event": "done",
                    "data": {"iterations": iteration + 1, "toolsUsed": [t.model_dump(by_alias=True) for t in tools_used], "finished": True},
                }
                return

            tool_call_list = [accumulated_tool_calls[k] for k in sorted(accumulated_tool_calls)]
            for tc in tool_call_list:
                yield {"event": "tool_call", "data": {"tool": tc["name"], "args": tc["arguments"]}}
                args = json.loads(tc["arguments"]) if tc["arguments"] else {}
                result = await self._invoke_tool(tc["name"], args, context)
                tools_used.append(ToolUsed(tool=tc["name"], input=args, output=result.output[:500]))
                messages.append(LLMMessage(role="assistant", content=accumulated_content, tool_calls=[tc]))
                messages.append(LLMMessage(role="tool", content=result.output, tool_call_id=tc["id"]))
                yield {"event": "tool_result", "data": {"tool": tc["name"], "output": result.output[:200]}}

        yield {"event": "done", "data": {"iterations": request.max_iterations, "toolsUsed": [], "finished": False}}

    def _build_messages(self, request: AgentChatRequest) -> list[LLMMessage]:
        messages: list[LLMMessage] = []
        if request.system_prompt:
            messages.append(LLMMessage(role="system", content=request.system_prompt))
        for m in request.history:
            messages.append(LLMMessage(role=m.get("role", "user"), content=m.get("content", "")))
        return messages

    def _resolve_tools(self, request: AgentChatRequest) -> list[str]:
        names = [t.get("name") for t in request.tools if t.get("name")]
        if request.allowed_dataset_ids and "knowledge_search" not in names:
            names.append("knowledge_search")
        if request.allowed_kb_ids and "graph_knowledge_update" not in names:
            names.append("graph_knowledge_update")
        return names

    def _build_context(self, request: AgentChatRequest) -> ToolContext:
        return ToolContext(
            allowed_dataset_ids=request.allowed_dataset_ids,
            allowed_kb_ids=request.allowed_kb_ids,
            enable_graph_search=request.enable_graph_search,
            tenant_id=1,
        )

    # 为消息添加额外的系统提示
    # 如果extra_prompt为空，不添加额外的系统提示
    def _with_extra_system(self, messages: list[LLMMessage], extra: str | None) -> list[LLMMessage]:
        if not extra:
            return messages
        return messages + [LLMMessage(role="system", content=extra)]

    def _build_extra(self, request: AgentChatRequest) -> dict:
        extra: dict = {
            "api_key": request.api_key,
            "base_url": request.api_endpoint,
        }
        config = request.config or {}
        provider = request.provider
        extra_headers = {}
        if provider == "openrouter":
            referer = config.get("http_referer") or config.get("site_url")
            title = config.get("x_openrouter_title") or config.get("app_name")
            if referer:
                extra_headers["HTTP-Referer"] = str(referer)
            if title:
                extra_headers["X-OpenRouter-Title"] = str(title)
        extra_headers.update(config.get("extra_headers") or {})
        if extra_headers:
            extra["extra_headers"] = extra_headers
        if request.enable_thinking:
            extra["enable_thinking"] = True
        return extra

    async def _invoke_tool(self, name: str, args: dict, context: ToolContext):
        """调用工具"""
        tool = self._registry.get(name)
        if not tool:
            return _ErrorResult(f"未知工具: {name}")
        try:
            return await tool.execute(args, context)
        except Exception as e:
            logger.exception("工具 %s 执行失败", name)
            return _ErrorResult(str(e))

class _ErrorResult:
    def __init__(self, msg: str):
        self.output = f'{{"error":"{msg}"}}'
        self.input = {}