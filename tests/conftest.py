"""
Pytest configuration and shared fixtures.
"""

import asyncio
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

import app.models  # noqa: F401
from app.core.auth import DEV_FIREBASE_UID
from app.core.config import Settings
from app.models.base import Base
from app.repositories.user_repo import UserRepository


@pytest.fixture(scope="session")
def event_loop():
    """Create a single event loop for all tests."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def test_settings() -> Settings:
    """Override settings for testing."""
    return Settings(
        APP_NAME="Movie Agent Test",
        DEBUG=True,
        DATABASE_URL="mysql+aiomysql://root:Admin123@localhost:3306/movie_agent_test",
        OPENAI_API_KEY="test",
        OPENAI_CHAT_MODEL_TIERS="gpt-4o-mini,gpt-4o",
        OMDB_API_KEY="test_key",
        AUTH_DEV_BYPASS=True,
    )


@pytest_asyncio.fixture
async def db_session(test_settings: Settings) -> AsyncGenerator[AsyncSession, None]:
    """Create a fresh database session for each test with clean tables."""
    engine = create_async_engine(test_settings.DATABASE_URL, echo=False)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(
        bind=engine, class_=AsyncSession, expire_on_commit=False
    )

    async with session_factory() as session:
        yield session

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)

    await engine.dispose()


@pytest_asyncio.fixture
async def test_user(db_session: AsyncSession):
    """Single test user for repository tests (matches AUTH_DEV_BYPASS identity)."""
    repo = UserRepository(db_session)
    user = await repo.upsert_from_claims(
        firebase_uid=DEV_FIREBASE_UID,
        email="test@example.com",
        display_name="Test User",
        photo_url=None,
        email_verified=True,
    )
    await db_session.commit()
    return user
