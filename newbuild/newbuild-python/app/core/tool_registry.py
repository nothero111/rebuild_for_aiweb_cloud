import logging
from typing import Iterable
from app.core.tool_base import BaseTool

logger = logging.getLogger(__name__)

class ToolRegistry:
    """工具注册表，支持按名称查找和批量注册"""

    def __init__(self):
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        if tool.name in self._tools:
            logger.warning("工具 %s 已注册，将被覆盖", tool.name)
        self._tools[tool.name] = tool
        logger.info("已注册工具: %s", tool.name)

    def register_all(self, tools: Iterable[BaseTool]) -> None:
        for tool in tools:
            self.register(tool)

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        # 下面代码说明为什么要list
# d = {"a": 1, "b": 2}
# v = d.keys()
# l = list(d.keys())
# d["c"] = 3
# print(list(v))  # ['a', 'b', 'c']  视图跟着字典变
# print(l)        # ['a', 'b']       列表是快照，不变
        return list(self._tools.keys())

    def schemas_for(self, names: list[str]) -> list[dict]:
        """根据工具名称列表返回对应的OpenAI工具定义"""
        if not names:
            return []
        schemas = []
        for name in names:
            tool = self._tools.get(name)
            if tool:
                schemas.append(tool.to_openai_schema())
        return schemas

    def all_schemas(self) -> list[dict]:
        return [t.to_openai_schema() for t in self._tools.values()]

_global_registry = ToolRegistry()

def get_registry() -> ToolRegistry:
    return _global_registry