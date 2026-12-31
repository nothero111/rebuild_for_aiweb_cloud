import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.config import get_settings
from app.infra.db import init_pool, close_pool
from app.core.tool_registry import get_registry
from app.tools.knowledge_search import KnowledgeSearchTool
from app.tools.graph_update import GraphKnowledgeUpdateTool
from app.tools.sentiment import SentimentTool
from app.providers.openai_provider import OpenAIProvider
from app.agents.react_agent import ReActAgent
from app.routers import ai, agent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



@asynccontextmanager
async def lifespan(app: FastAPI):

    settings = get_settings()
    logger.info("启动 %s", settings.app_name)

    # 暂时先不连接数据库
    # init_pool()

    registry = get_registry()
    registry.register_all([
        KnowledgeSearchTool(),
        GraphKnowledgeUpdateTool(),
        SentimentTool(),
    ])
    logger.info("已注册工具: %s", registry.names())
    # 把agent挂载到app.state.agent
    app.state.agent = ReActAgent(provider=OpenAIProvider(), registry=registry)
    logger.info("ReActAgent 已初始化")

    yield
    # 关闭agent
    app.state.agent = None

    # close_pool()
    logger.info("已关闭")

app = FastAPI(title="newbuild-python", version="1.0.0", lifespan=lifespan)
app.include_router(ai.router)
app.include_router(agent.router)
