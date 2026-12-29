# 定义工具类
from abc import ABC, abstractmethod
from typing import Any
from pydantic import BaseModel, Field

class ToolContext(BaseModel):
    """工具执行上下文，传递安全边界内的运行时信息"""
    allowed_dataset_ids: list[str] = Field(default_factory=list)
    allowed_kb_ids: list[int] = Field(default_factory=list)
    enable_graph_search: bool = True
    tenant_id: int = 1

    class Config:
        arbitrary_types_allowed = True

class ToolResult(BaseModel):
    """工具执行结果"""
    output: str = Field(description="返回给 LLM 的文本内容")
    references: list[dict[str, Any]] = Field(default_factory=list, description="引用元数据，供前端展示")

class BaseTool(ABC):
    """工具抽象基类，所有工具必须继承并实现 name/description/parameters/execute"""
    name: str
    description: str
    parameters: dict

    @abstractmethod
    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        ...

    def to_openai_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }