# 与llm交互的模型
from typing import Any
from pydantic import BaseModel, Field

# 请求模型类
class AgentChatRequest(BaseModel):
    # 模型编码
    model_code: str = Field(alias="modelCode")
    # api地址
    api_endpoint: str = Field(alias="apiEndpoint")
    # api密钥
    api_key: str = Field(alias="apiKey")
    provider: str = Field(default="openai")
    system_prompt: str = Field(default="", alias="systemPrompt")
    # 历史消息
    history: list[dict[str, Any]] = Field(default_factory=list)
    tools: list[dict[str, Any]] = Field(default_factory=list, description="工具名称列表或简化定义")
    # ReAct最大次数
    max_iterations: int = Field(default=10, ge=1, le=50, alias="maxIterations")
    # 允许的数据集id
    allowed_dataset_ids: list[str] = Field(default_factory=list, alias="allowedDatasetIds")
    # 允许的访问的知识库
    allowed_kb_ids: list[int] = Field(default_factory=list, alias="allowedKbIds")
    # 是否开启思考
    enable_thinking: bool = Field(default=False, alias="enableThinking")
    # 是否开启知识图谱搜素
    enable_graph_search: bool = Field(default=True, alias="enableGraphSearch")
    config: dict[str, Any] = Field(default_factory=dict)

    model_config = {"populate_by_name": True}

class ToolUsed(BaseModel):
    tool: str
    input: dict[str, Any]
    output: str = ""
    references: list[dict[str, Any]] = Field(default_factory=list)

# 响应模型类
class AgentChatResponse(BaseModel):
    code: int = 200
    msg: str = "success"
    data: str = ""
    iterations: int = 0
    tools_used: list[ToolUsed] = Field(default_factory=list, alias="toolsUsed")
    reasoning: str = ""
    references: list[dict[str, Any]] = Field(default_factory=list)
    finished: bool = True

    model_config = {"populate_by_name": True}
