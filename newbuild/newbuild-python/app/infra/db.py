import logging
from contextlib import asynccontextmanager
from psycopg_pool import AsyncConnectionPool
from app.config import get_settings

logger = logging.getLogger(__name__)

_pool: AsyncConnectionPool | None = None

def init_pool():
    global _pool
    settings = get_settings().db
    _pool = AsyncConnectionPool(
        conninfo=f"host={settings.host} port={settings.port} dbname={settings.name} "
                 f"user={settings.user} password={settings.password}",
        min_size=settings.pool_min_size,
        max_size=settings.pool_max_size,
        timeout=settings.connect_timeout,
        open=False,
    )
    _pool.open(wait=True)
    logger.info("数据库连接池已初始化 min=%d max=%d", settings.pool_min_size, settings.pool_max_size)

def close_pool():
    global _pool
    if _pool:
        _pool.close()
        _pool = None

@asynccontextmanager
async def get_conn():
    if _pool is None:
        raise RuntimeError("数据库连接池未初始化，请先调用 init_pool()")
    async with _pool.connection() as conn:
        # 这里的 conn 是一个从 PostgreSQL 异步连接池里借出来的 
        # psycopg.AsyncConnection 对象（psycopg v3 的异步连接对象）。
        yield conn