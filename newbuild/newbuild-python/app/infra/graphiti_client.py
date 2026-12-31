import logging
from typing import Any
'''这个文件写的有问题'''

logger = logging.getLogger(__name__)

_initialized = False
_graphiti = None
class GraphitiClient:
    def __init__(self):
        self._graphiti = None

    def make_group_id(self, tenant_id: int, kb_id: int) -> str:
        return f"tenant_{tenant_id}_kb_{kb_id}"

    @staticmethod
    async def get_graphiti():
        """惰性初始化 Graphiti，未安装时返回 None"""
        global _initialized, _graphiti
        if _graphiti is None:
            try:
                import graphiti_service as gs
                _graphiti = gs
                await gs.get_graphiti()
                _initialized = True
                logger.info("Graphiti 已初始化")
            except ImportError:
                logger.debug("graphiti_service 未安装，图谱功能降级")
                _graphiti = False
            except Exception as e:
                logger.warning("Graphiti 初始化失败: %s", e)
                _graphiti = False
        return _graphiti if _graphiti else None

    async def search_graph(query: str, group_id: str, num_results: int = 5) -> dict[str, Any]:
        gs = await GraphitiClient.get_graphiti()
        if not gs:
            return {"edges": []}
        try:
            return await gs.search_graph(query=query, group_id=group_id, num_results=num_results)
        except Exception as e:
            logger.warning("图谱检索失败: %s", e)
            return {"edges": []}

    async def add_episode(content: str, group_id: str, source: str = "conversation", source_description: str = "") -> Any:
        gs = await GraphitiClient.get_graphiti()
        if not gs:
            return None
        return await gs.add_episode(content=content, group_id=group_id, source=source, source_description=source_description)