from pgvector.psycopg import register_vector_async
from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine

from veriheal.config import Settings

engine = create_async_engine(Settings().database_url, pool_pre_ping=True)


@event.listens_for(engine.sync_engine, "connect")
def configure_vector(connection, _record):
    connection.run_async(register_vector_async)
