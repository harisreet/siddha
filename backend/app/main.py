"""FastAPI entrypoint for SiddhaVerse AI."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import config
from .database import db_manager
from .routes.translations import router as translations_router

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(_: FastAPI):
    await db_manager.connect()
    try:
        yield
    finally:
        await db_manager.close()


app = FastAPI(
    title="SiddhaVerse AI API",
    description="FastAPI backend for translating classical Tamil Siddha verses and storing outputs in MongoDB.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(translations_router)


@app.get("/")
async def root():
    return {
        "service": "SiddhaVerse AI API",
        "docs": "/docs",
        "status": "/api/status",
    }
