from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str = "postgresql+psycopg://veriheal:veriheal_local@localhost/veriheal"
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
