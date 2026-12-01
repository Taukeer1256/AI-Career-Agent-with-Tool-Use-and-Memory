"""Long-term user memory inspection and deletion endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.memory import delete_user_memory, load_user_memory
from app.api.deps import get_current_user, verify_api_key
from app.db.models import User
from app.db.session import get_db
from app.rate_limit import check_rate_limit
from app.schemas.memory import MemoryDeleteResponse, MemoryViewResponse, UserProfileMemory

router = APIRouter(
    tags=["memory"],
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)


@router.get(
    "/memory",
    response_model=MemoryViewResponse,
    summary="View stored long-term profile facts and rolling summary for the user",
)
async def get_memory(
    db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
) -> MemoryViewResponse:
    """Return the authenticated user's persisted long-term profile and summary."""
    loaded = await load_user_memory(db, user.id)
    profile = UserProfileMemory.model_validate(loaded.profile) if loaded.profile else None

    return MemoryViewResponse(
        user_id=user.id,
        external_id=user.external_id,
        profile=profile,
        profile_version=loaded.profile_row.version if loaded.profile_row else None,
        profile_updated_at=loaded.profile_row.updated_at if loaded.profile_row else None,
        rolling_summary=loaded.summary,
        summary_version=loaded.summary_row.version if loaded.summary_row else None,
        summary_updated_at=loaded.summary_row.updated_at if loaded.summary_row else None,
    )


@router.delete(
    "/memory",
    response_model=MemoryDeleteResponse,
    summary="Delete all stored long-term memories for the authenticated user",
)
async def delete_memory(
    db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
) -> MemoryDeleteResponse:
    """Remove all long-term profile and summary memories for the authenticated user."""
    deleted_count = await delete_user_memory(db, user.id)
    return MemoryDeleteResponse(
        deleted_count=deleted_count,
        message=f"Deleted {deleted_count} memory record(s) for user '{user.external_id}'.",
    )
