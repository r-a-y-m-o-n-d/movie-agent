"""
Chat controller — thin API layer for conversation endpoints.
All business logic is delegated to ChatService.
"""

import json

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.database import AsyncSessionLocal
from app.core.dependencies import (
    get_config,
    get_current_user,
    get_current_user_optional,
    get_db,
    resolve_chat_user_from_id_token,
)
from app.core.logging import get_logger
from app.core.rate_limit import (
    can_open_ws_connection,
    client_ip_from_request,
    client_ip_from_websocket,
    enforce_chat_http_rate_limit,
    enforce_chat_ws_rate_limit,
    register_ws_connection,
    release_ws_connection,
)
from app.models.user import User
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    ConversationDetail,
    ConversationSummary,
    FeedbackRequest,
)
from app.services.chat_service import ChatService

router = APIRouter(prefix="/chat", tags=["Chat"])
logger = get_logger(__name__)


def _get_chat_service(
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_config),
) -> ChatService:
    """Dependency: inject ChatService with its dependencies."""
    return ChatService(session=db, settings=settings)


@router.post(
    "",
    response_model=ChatResponse,
    summary="Send a message to the movie agent",
    description="Send a message and receive an AI response. "
    "Omit conversation_id to start a new conversation.",
)
async def chat(
    request: ChatRequest,
    http_request: Request,
    settings: Settings = Depends(get_config),
    current_user: User | None = Depends(get_current_user_optional),
    service: ChatService = Depends(_get_chat_service),
) -> ChatResponse:
    """Process a user message and return the agent's response."""
    ip = client_ip_from_request(http_request)
    identifier = current_user.id if current_user else f"ip:{ip}"
    await enforce_chat_http_rate_limit(
        http_request,
        identifier=identifier,
        enabled=settings.RATE_LIMIT_ENABLED,
        limit_per_minute=settings.CHAT_RATE_LIMIT_PER_MINUTE,
    )
    return await service.process_message(
        message=request.message,
        conversation_id=request.conversation_id,
        user_id=current_user.id if current_user else None,
    )


@router.websocket("/ws")
async def chat_websocket(websocket: WebSocket):
    """Real-time streaming chat.

    Optional ``id_token`` for authenticated users; omit for anonymous.
    """
    await websocket.accept()
    settings = get_settings()
    client_ip = client_ip_from_websocket(websocket)
    ws_registered = False
    if not can_open_ws_connection(
        client_ip,
        enabled=settings.RATE_LIMIT_ENABLED,
        max_connections=settings.CHAT_WS_MAX_CONNECTIONS_PER_IP,
    ):
        await websocket.send_text(
            json.dumps({"type": "error", "content": "Too many active connections."})
        )
        await websocket.close(code=4429)
        return
    register_ws_connection(client_ip, enabled=settings.RATE_LIMIT_ENABLED)
    ws_registered = True
    try:
        data = await websocket.receive_json()
    except WebSocketDisconnect:
        if ws_registered:
            release_ws_connection(client_ip, enabled=settings.RATE_LIMIT_ENABLED)
        return

    id_token = data.get("id_token")
    message = data.get("message")
    conversation_id = data.get("conversation_id")
    regenerate = bool(data.get("regenerate"))

    async with AsyncSessionLocal() as session:
        try:
            user = await resolve_chat_user_from_id_token(session, settings, id_token)
        except HTTPException as e:
            logger.warning("WebSocket auth failure: %s", e.detail)
            await websocket.send_text(
                json.dumps({"type": "error", "content": "Authentication failed."})
            )
            await websocket.close(code=4401)
            if ws_registered:
                release_ws_connection(client_ip, enabled=settings.RATE_LIMIT_ENABLED)
            return
        try:
            identifier = user.id if user else f"ip:{client_ip}"
            allowed = await enforce_chat_ws_rate_limit(
                websocket,
                identifier=identifier,
                enabled=settings.RATE_LIMIT_ENABLED,
                limit_per_minute=settings.CHAT_WS_RATE_LIMIT_PER_MINUTE,
            )
            if not allowed:
                await websocket.send_text(
                    json.dumps({"type": "error", "content": "Rate limit exceeded."})
                )
                await websocket.close(code=4429)
                return
            service = ChatService(session=session, settings=settings)
            async for chunk in service.stream_message(
                message=message,
                conversation_id=conversation_id,
                user_id=user.id if user else None,
                regenerate=regenerate,
            ):
                await websocket.send_text(chunk)
            await session.commit()
        except WebSocketDisconnect:
            await session.rollback()
        except Exception as e:
            await session.rollback()
            logger.error("WebSocket chat error: %s", e, exc_info=True)
            try:
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "error",
                            "content": "Unable to process request right now.",
                            "status_code": status.HTTP_500_INTERNAL_SERVER_ERROR,
                        }
                    )
                )
            except Exception:
                pass
        finally:
            if ws_registered:
                release_ws_connection(client_ip, enabled=settings.RATE_LIMIT_ENABLED)
            try:
                await websocket.close()
            except Exception:
                pass


@router.get(
    "/conversations",
    response_model=list[ConversationSummary],
    summary="List all conversations",
)
async def list_conversations(
    offset: int = 0,
    limit: int = 20,
    current_user: User | None = Depends(get_current_user_optional),
    service: ChatService = Depends(_get_chat_service),
) -> list[ConversationSummary]:
    """List conversations, most recent first."""
    return await service.list_conversations(
        current_user.id if current_user else None,
        offset=offset,
        limit=limit,
    )


@router.get(
    "/{conversation_id}",
    response_model=ConversationDetail,
    summary="Get conversation with messages",
)
async def get_conversation(
    conversation_id: str,
    current_user: User | None = Depends(get_current_user_optional),
    service: ChatService = Depends(_get_chat_service),
) -> ConversationDetail:
    """Retrieve a conversation and all its messages."""
    return await service.get_conversation(
        conversation_id,
        user_id=current_user.id if current_user else None,
    )


@router.delete(
    "/{conversation_id}",
    summary="Delete a conversation",
    status_code=204,
)
async def delete_conversation(
    conversation_id: str,
    current_user: User | None = Depends(get_current_user_optional),
    service: ChatService = Depends(_get_chat_service),
) -> None:
    """Delete a conversation and all its messages."""
    await service.delete_conversation(
        conversation_id,
        user_id=current_user.id if current_user else None,
    )


@router.post(
    "/message/{message_id}/feedback",
    summary="Submit user feedback for a message",
)
async def submit_feedback(
    message_id: str,
    request: FeedbackRequest,
    current_user: User = Depends(get_current_user),
    service: ChatService = Depends(_get_chat_service),
) -> dict:
    """Mark a message as liked/disliked."""
    message = await service.submit_feedback(
        message_id, request.is_liked, user_id=current_user.id
    )
    return {"status": "success", "message_id": message.id, "is_liked": message.is_liked}


@router.get("/analytics/tool-usage", summary="Tool usage analytics")
async def tool_usage_stats(
    tool_name: str | None = None,
    current_user: User | None = Depends(get_current_user_optional),
    service: ChatService = Depends(_get_chat_service),
) -> list[dict]:
    return await service.get_tool_usage_stats(
        tool_name=tool_name,
        user_id=current_user.id if current_user else None,
    )


@router.get("/analytics/run-failures", summary="Run step failure breakdown")
async def run_failure_breakdown(
    current_user: User | None = Depends(get_current_user_optional),
    service: ChatService = Depends(_get_chat_service),
) -> list[dict]:
    return await service.get_run_failure_breakdown(
        user_id=current_user.id if current_user else None,
    )


@router.get("/analytics/cache-decisions", summary="Semantic cache decision stats")
async def cache_decision_stats(
    current_user: User | None = Depends(get_current_user_optional),
    service: ChatService = Depends(_get_chat_service),
) -> list[dict]:
    return await service.get_cache_decision_stats(
        user_id=current_user.id if current_user else None,
    )
