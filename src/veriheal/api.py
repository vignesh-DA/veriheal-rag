from fastapi import FastAPI
from sqlalchemy import text

from veriheal.db.session import engine

app = FastAPI(title="VeriHeal")


@app.get("/health")
async def health():
    async with engine.connect() as connection:
        version = await connection.scalar(text("SELECT version_num FROM alembic_version"))
    return {"schema_revision": version}
