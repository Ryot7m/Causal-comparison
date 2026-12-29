import os
import sys
from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from app.database import engine

print("cwd =", os.getcwd())
print("sys.path =", sys.path)

from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from app.api import router
from app.config import API_TITLE, API_VERSION
from app.predict_api import router as prediction_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("=" * 50)
    print("API started successfully!")
    print("Swagger UI: http://localhost:8080/docs")
    print("=" * 50)

    yield

app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    docs_url="/docs",
    lifespan=lifespan
)

app.include_router(router)
app.include_router(prediction_router)

dashboard_dir = Path(__file__).resolve().parent.parent / "dashboard"
app.mount("/dashboard", StaticFiles(directory=dashboard_dir, html=True), name="dashboard")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/health/ready")
def readiness():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Database unavailable")

    return {"status": "ready"}