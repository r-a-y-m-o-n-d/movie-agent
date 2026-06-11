"""
Redis core module for connection management and RediSearch index initialization.
"""

import redis.asyncio as redis

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# Using a global client for the app lifecycle
redis_client: redis.Redis | None = None

async def init_redis():
    """Initialize the Redis connection and search index."""
    global redis_client
    settings = get_settings()
    
    logger.info(f"Connecting to Redis at {settings.REDIS_URL}...")
    redis_client = redis.from_url(settings.REDIS_URL, decode_responses=False)
    
    # Initialize the index
    await setup_redis_index(redis_client)

async def close_redis():
    """Close the Redis connection."""
    global redis_client
    if redis_client:
        await redis_client.aclose()


async def setup_redis_index(client: redis.Redis):
    """
    Creates the RediSearch index for semantic Q&A cache vectors (OpenAI embeddings).
    If you previously used Ollama/nomic (768-dim), drop the index and re-create:
    ``FT.DROPINDEX idx:movies`` then restart the API.
    """
    settings = get_settings()
    dim = settings.REDIS_VECTOR_DIM
    index_name = "idx:movies"
    try:
        await client.execute_command(
            "FT.CREATE", index_name,
            "ON", "HASH",
            "PREFIX", "1", "movie:",
            "SCHEMA",
            "query", "TEXT",
            "embedding", "VECTOR", "HNSW", "6",
            "TYPE", "FLOAT32",
            "DIM", str(dim),
            "DISTANCE_METRIC", "COSINE"
        )
        logger.info("Successfully created Redis index %s (DIM=%s)", index_name, dim)
    except Exception as e:
        logger.info(f"Index may already exist or error: {e}")
