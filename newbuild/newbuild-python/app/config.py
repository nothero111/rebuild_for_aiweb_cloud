from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class DatabaseSettings(BaseSettings):
    # SettingsConfigDict:告诉去读哪个配置文件
    # .env是实际去读的配置文件，.env.example是给其他人看的
    # env_prefix意思是.env的host会有DB_，比如
    model_config = SettingsConfigDict(env_prefix="DB_", env_file=".env", extra="ignore")

    host: str = Field(default="127.0.0.1")
    port: int = Field(default=5432)
    name: str = Field(default="rycloud")
    user: str = Field(default="postgres")
    password: str = Field(default="")  # 必须从环境变量注入，无默认密码
    pool_min_size: int = Field(default=2)
    pool_max_size: int = Field(default=10)
    connect_timeout: int = Field(default=5)

class RagflowSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAGFLOW_", env_file=".env", extra="ignore")

    url: str = Field(default="")
    api_key: str = Field(default="")
    timeout: int = Field(default=30)

class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = Field(default="newbuild-python")
    debug: bool = Field(default=False)
    db: DatabaseSettings = Field(default_factory=DatabaseSettings)
    ragflow: RagflowSettings = Field(default_factory=RagflowSettings)
    default_tenant_id: int = Field(default=1)

@lru_cache
def get_settings() -> AppSettings:
    return AppSettings()