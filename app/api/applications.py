"""Application tracking API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.tools.applications import fetch_user_applications
from app.api.deps import get_current_user, verify_api_key
from app.db.models import ApplicationStatus, User
from app.db.session import get_db
from app.rate_limit import check_rate_limit
from app.schemas.applications import ListApplicationsOutput

router = APIRouter(
    tags=["applications"],
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)


@router.get(
    "/applications",
    response_model=ListApplicationsOutput,
    summary="List the authenticated user's tracked job applications",
)
async def list_applications_endpoint(
    status_filter: ApplicationStatus | None = Query(
        default=None,
        alias="status",
        description="Optional filter: saved, applied, interview, offer, or rejected.",
    ),
    db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
) -> ListApplicationsOutput:
    """Return tracked job applications ordered by latest update."""
    items = await fetch_user_applications(db, user_id=user.id, status=status_filter)
    return ListApplicationsOutput(applications=items, total=len(items))
