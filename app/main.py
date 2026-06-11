"""
FastAPI application factory.

Creates and configures the application with:
- Lifespan management (DB init/cleanup)
- CORS middleware
- Exception handlers
- Router registration
"""

from contextlib import asynccontextmanager
from collections.abc import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.core.config import get_settings
from app.core.langfuse_setup import configure_langfuse
from app.core.firebase_admin import init_firebase
from app.core.database import init_db, shutdown_db
from app.core.redis import init_redis, close_redis
from app.core.exceptions import register_exception_handlers
from app.core.logging import setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifecycle: startup and shutdown events."""
    # ── Startup ──────────────────────────────────────
    setup_logging()

    from app.core.logging import get_logger
    logger = get_logger(__name__)

    settings = get_settings()
    if "CHANGE_ME" in (settings.DATABASE_URL or ""):
        raise RuntimeError("DATABASE_URL must be explicitly configured before startup.")
    configure_langfuse(settings)
    init_firebase(settings)

    logger.info("🚀 Starting Movie Agent API...")
    await init_db()
    logger.info("✅ Database initialized")
    
    await init_redis()
    logger.info("✅ Redis initialized")

    if settings.openai_configured:
        tiers = settings.openai_chat_tiers
        logger.info(
            "🤖 OpenAI chat tiers: %s | embeddings: %s",
            ",".join(tiers) if tiers else "(default)",
            settings.OPENAI_EMBEDDING_MODEL,
        )
    else:
        logger.error(
            "OPENAI_API_KEY is not set — chat, Redis semantic cache, and the agent require OpenAI.",
        )
    logger.info(f"🎬 OMDb configured: {settings.omdb_configured}")

    react_proc = None
    if settings.DEBUG and settings.AUTO_START_REACT_DEV:
        from app.core.react_dev import schedule_open_browser, start_react_dev_server

        react_proc = start_react_dev_server(
            logger,
            url=settings.REACT_DEV_URL,
        )
        if react_proc and settings.OPEN_REACT_BROWSER:
            schedule_open_browser(settings.REACT_DEV_URL, logger)

    yield

    # ── Shutdown ─────────────────────────────────────
    logger.info("👋 Shutting down Movie Agent API...")
    if settings.DEBUG and settings.AUTO_START_REACT_DEV and react_proc is not None:
        from app.core.react_dev import stop_react_dev_server

        stop_react_dev_server(react_proc, logger)
    await close_redis()
    await shutdown_db()


def create_app() -> FastAPI:
    """Application factory — creates and configures the FastAPI app."""
    settings = get_settings()

    app = FastAPI(
        title=settings.APP_NAME,
        description=(
            "🎬 An AI-powered movie agent built with FastAPI and LangChain. "
            "Chat about movies, get recommendations, search for films, "
            "and discover trending content — powered by OpenAI."
        ),
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # ── Middleware ────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Exception Handlers ───────────────────────────
    register_exception_handlers(app)

    # ── Routers ──────────────────────────────────────
    from app.controllers.health_controller import router as health_router
    from app.controllers.auth_controller import router as auth_router
    from app.controllers.chat_controller import router as chat_router
    from app.controllers.movie_controller import router as movie_router

    app.include_router(health_router)
    app.include_router(auth_router, prefix="/api/v1")
    app.include_router(chat_router, prefix="/api/v1")
    app.include_router(movie_router, prefix="/api/v1")

    # ── Static Files ─────────────────────────────────
    import os
    if not os.path.exists("static"):
        os.makedirs("static")
    app.mount("/", StaticFiles(directory="static", html=True), name="static")

    return app


# Module-level app instance for uvicorn
app = create_app()
