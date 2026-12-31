import json
import logging
import time
from typing import Any
import httpx
from app.core.tool_base import BaseTool, ToolContext, ToolResult
from app.config import get_settings
from app.infra.db import get_conn

logger = logging.getLogger(__name__)

class KnowledgeSearchTool(BaseTool):
    """RAGFlow 向量检索 + Graphiti 图谱检索混合工具"""

    name = "knowledge_search"
    description = (
        "在知识库中语义检索相关文档内容。当用户的问题需要查找资料、引用文档或回答专业问题时，必须调用此工具。"
    )
    # similarity_threshold（相似度阈值）是语义检索里用来过滤低相关结果的“及格线”。
    parameters = {
        "type": "object",
        "required": ["query"],
        "properties": {
            "query": {"type": "string", "description": "检索关键词或问题，尽量简洁精准"},
            "top_k": {"type": "integer", "description": "返回结果数量，默认5", "default": 5},
            "similarity_threshold": {"type": "number", "description": "最小相似度(0.1-0.9)，默认0.3", "default": 0.3},
        },
    }

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        query = arguments.get("query", "")
        if not query:
            return ToolResult(output=json.dumps({"error": "query 不能为空"}, ensure_ascii=False))

        top_k = min(arguments.get("top_k", 5), 20)
        similarity_threshold = max(0.1, min(arguments.get("similarity_threshold", 0.3), 0.9))

        if not context.allowed_dataset_ids:
            return ToolResult(output=json.dumps({"error": "没有可用的知识库"}, ensure_ascii=False))

        start = time.time()
        # 下面等待检索数据，返回结果后，再继续执行后续逻辑
        ragflow_result = await self._ragflow_retrieve(
            query, context.allowed_dataset_ids, top_k, similarity_threshold
        )
        elapsed_ms = int((time.time() - start) * 1000)

        # 打印日志
        await self._log_access(query, len(ragflow_result.get("results", [])),
                               ragflow_result.get("top_score", 0.0), elapsed_ms, context)

        return ToolResult(
            output=json.dumps(ragflow_result, ensure_ascii=False),
            references=ragflow_result.get("results", []),
        )

    async def _ragflow_retrieve(
        self, query: str, dataset_ids: list[str], top_k: int, similarity_threshold: float
    ) -> dict:
        settings = get_settings().ragflow
        if not settings.url or not settings.api_key:
            return {"error": "RAGFlow 未配置"}

        url = f"{settings.url}/api/v1/retrieval"
        headers = {"Authorization": f"Bearer {settings.api_key}", "Content-Type": "application/json"}
        body = {
            "question": query,
            "dataset_ids": dataset_ids,
            "top_k": top_k,
            "similarity_threshold": similarity_threshold,
        }

        try:
            async with httpx.AsyncClient(timeout=settings.timeout) as client:
                resp = await client.post(url, json=body, headers=headers)
                resp.raise_for_status()
                result = resp.json()

            if result.get("code") != 0 or not result.get("data"):
                return {"error": f"RAGFlow 返回异常: {result.get('message', '未知错误')}"}

            chunks = result["data"].get("chunks", [])
            if not chunks:
                return {"query": query, "results": [], "message": f"在 {len(dataset_ids)} 个知识库中未找到相关内容"}

            formatted = []
            top_score = 0.0
            for idx, chunk in enumerate(chunks[:top_k]):
                sim = chunk.get("similarity", 0)
                top_score = max(top_score, sim)
                formatted.append({
                    "refId": idx + 1,
                    "content": chunk.get("content_with_weight", chunk.get("content", ""))[:800],
                    "document": chunk.get("document_keyword", chunk.get("docnm_kwd", "")),
                    "documentId": chunk.get("document_id", ""),
                    "datasetId": chunk.get("dataset_id", ""),
                    "chunkId": chunk.get("chunk_id", ""),
                    "similarity": round(sim, 4),
                })

            return {"query": query, "results": formatted, "total": len(chunks), "top_score": top_score}

        except httpx.TimeoutException:
            return {"error": "RAGFlow 检索超时"}
        except Exception as e:
            logger.exception("RAGFlow 检索失败")
            return {"error": f"RAGFlow 检索失败: {e}"}

    async def _log_access(
        self, query: str, result_count: int, top_score: float,
        response_time_ms: int, context: ToolContext
    ):
        try:
            async with get_conn() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(
                        """INSERT INTO cs_knowledge_access_log
                           (tenant_id, access_type, accessor_type, query_text, result_count,
                            top_score, response_time, create_time)
                           VALUES (%s, %s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP)""",
                        (context.tenant_id, "RETRIEVAL", "SYSTEM", query[:500],
                         result_count, round(top_score, 4), response_time_ms),
                    )
        except Exception:
            logger.warning("知识库检索日志记录失败（不影响主流程）", exc_info=True)