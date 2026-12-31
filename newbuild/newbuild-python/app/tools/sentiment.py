import json
from typing import Any
from app.core.tool_base import BaseTool, ToolContext, ToolResult
import logging
logger = logging.getLogger(__name__)

class SentimentTool(BaseTool):
    """简单情感分析工具"""

    name = "sentiment_analysis"
    description = "对给定文本进行情感分析，返回 positive/negative/neutral"
    parameters = {
        "type": "object",
        # required字段表示必填的text参数
        "required": ["text"],
        "properties": {
            "text": {"type": "string", "description": "要分析的文本"},
        },
    }

    _POSITIVE = ["好", "棒", "喜欢", "优秀", "满意", "开心", "快乐"]
    _NEGATIVE = ["差", "不好", "讨厌", "失望", "生气", "难过", "糟糕"]

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        """执行情感分析"""
        # 前端传过来的是一个json字符串，需要先解析为字典格式
        arguments = json.loads(arguments)
        # 简单的实现，实际应用中需要更复杂的模型
        text = arguments.get("text")
        pos = sum(1 for w in self._POSITIVE if w in text)
        neg = sum(1 for w in self._NEGATIVE if w in text)
        sentiment = "positive" if pos > neg else ("negative" if neg > pos else "neutral")
        return ToolResult(output=json.dumps(
            {"text": text[:100], "sentiment": sentiment, "positive": pos, "negative": neg},
            ensure_ascii=False,
        ))