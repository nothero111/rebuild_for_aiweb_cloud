import json
import logging
from typing import Any
from app.core.tool_base import BaseTool, ToolContext, ToolResult

logger = logging.getLogger(__name__)

class GraphKnowledgeUpdateTool(BaseTool):
    """将对话中发现的事实写入知识图谱"""

    name = "graph_knowledge_update"
    description = (
        "将对话中发现的有价值信息写入知识图谱，用于沉淀知识和增强未来问答。"
        "仅在用户提供了新的事实信息、纠正了错误知识、或显式要求记录某件事时使用。"
        "不要对日常闲聊、问候、意见表达等使用。"
    )
    parameters = {
        "type": "object",
        "required": ["fact"],
        "properties": {
            "fact": {
                "type": "string",
                "description": "要记录的事实描述，应包含主语+谓语+宾语的完整表述",
            },
            "source_description": {
                "type": "string",
                "description": "知识来源说明",
                "default": "对话中归集",
            },
        },
    }

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        fact = arguments.get("fact", "").strip()
        if not fact:
            return ToolResult(output=json.dumps({"status": "skipped", "message": "事实描述为空"}, ensure_ascii=False))

        if not context.allowed_kb_ids:
            return ToolResult(output=json.dumps({"status": "skipped", "message": "无可用图谱知识库"}, ensure_ascii=False))

        source_desc = arguments.get("source_description", "对话中归集")
        target_kb_id = context.allowed_kb_ids[0]

        try:
            from app.infra.graphiti_client import get_graphiti
            from app.infra.graphiti_client import make_group_id
            gs = await get_graphiti()
            group_id = make_group_id(context.tenant_id, target_kb_id)
            await gs.add_episode(content=fact, group_id=group_id, source="conversation", source_description=source_desc)
            logger.info("对话知识归集成功: fact=%s, kb_id=%d", fact[:60], target_kb_id)
            return ToolResult(output=json.dumps({"status": "recorded", "fact": fact, "kb_id": target_kb_id}, ensure_ascii=False))
        except ImportError:
            return ToolResult(output=json.dumps({"status": "skipped", "message": "Graphiti 未安装"}, ensure_ascii=False))
        except Exception as e:
            logger.warning("对话知识归集失败: %s", e)
            return ToolResult(output=json.dumps({"status": "failed", "message": str(e)}, ensure_ascii=False))