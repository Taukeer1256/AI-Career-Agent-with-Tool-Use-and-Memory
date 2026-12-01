"""Application tracking tools: save_application, list_applications, and update_application."""

from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.tools.helpers import ToolLookupError, resolve_job
from app.agent.tools.registry import BaseTool, ToolContext
from app.db.models import Application, ApplicationStatus, Job, utc_now
from app.schemas.applications import (
    ApplicationItem,
    ListApplicationsInput,
    ListApplicationsOutput,
    SaveApplicationInput,
    UpdateApplicationInput,
)


async def fetch_user_applications(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    status: ApplicationStatus | None = None,
) -> list[ApplicationItem]:
    """Fetch a user's tracked job applications joined with job details."""
    stmt = (
        select(Application, Job)
        .join(Job, Application.job_id == Job.id)
        .where(Application.user_id == user_id)
    )
    if status is not None:
        stmt = stmt.where(Application.status == status.value)
    stmt = stmt.order_by(Application.updated_at.desc(), Application.created_at.desc())

    rows = (await db.execute(stmt)).all()
    return [_to_application_item(app_row, job_row) for app_row, job_row in rows]


class SaveApplicationTool(BaseTool[SaveApplicationInput, ApplicationItem]):
    """Idempotently create or update a tracked job application for (user_id, job_id)."""

    name = "save_application"
    description = (
        "Save or update a job application status and notes for a target job_id. "
        "Idempotent: calling again for the same job updates the existing record."
    )
    input_model = SaveApplicationInput
    output_model = ApplicationItem

    async def execute(self, args: SaveApplicationInput, ctx: ToolContext) -> ApplicationItem:
        """Upsert an application row keyed by (ctx.user_id, job.id)."""
        job = await resolve_job(ctx.db, args.job_id)

        existing = (
            await ctx.db.execute(
                select(Application).where(
                    Application.user_id == ctx.user_id,
                    Application.job_id == job.id,
                )
            )
        ).scalar_one_or_none()

        if existing is not None:
            _apply_updates(
                existing,
                status=args.status,
                notes=args.notes,
                cover_letter=args.cover_letter,
            )
            await ctx.db.flush()
            return _to_application_item(existing, job, created=False)

        now = utc_now()
        new_app = Application(
            user_id=ctx.user_id,
            job_id=job.id,
            status=args.status.value,
            notes=args.notes,
            cover_letter=args.cover_letter,
            applied_at=now if args.status == ApplicationStatus.APPLIED else None,
        )
        try:
            async with ctx.db.begin_nested():
                ctx.db.add(new_app)
                await ctx.db.flush()
            return _to_application_item(new_app, job, created=True)
        except IntegrityError:
            # Handle concurrent save for the same (user_id, job_id) idempotently.
            existing = (
                await ctx.db.execute(
                    select(Application).where(
                        Application.user_id == ctx.user_id,
                        Application.job_id == job.id,
                    )
                )
            ).scalar_one()
            _apply_updates(
                existing,
                status=args.status,
                notes=args.notes,
                cover_letter=args.cover_letter,
            )
            await ctx.db.flush()
            return _to_application_item(existing, job, created=False)


class ListApplicationsTool(BaseTool[ListApplicationsInput, ListApplicationsOutput]):
    """List the user's tracked job applications, optionally filtered by status."""

    name = "list_applications"
    description = (
        "List all tracked job applications for the current user, optionally filtered by status."
    )
    input_model = ListApplicationsInput
    output_model = ListApplicationsOutput

    async def execute(
        self, args: ListApplicationsInput, ctx: ToolContext
    ) -> ListApplicationsOutput:
        """Query applications owned by ctx.user_id."""
        items = await fetch_user_applications(ctx.db, user_id=ctx.user_id, status=args.status)
        return ListApplicationsOutput(applications=items, total=len(items))


class UpdateApplicationTool(BaseTool[UpdateApplicationInput, ApplicationItem]):
    """Update the status and optional notes of an existing application by its ID."""

    name = "update_application"
    description = (
        "Update the status (saved, applied, interview, offer, rejected) and optional notes "
        "for an existing application by application ID."
    )
    input_model = UpdateApplicationInput
    output_model = ApplicationItem

    async def execute(self, args: UpdateApplicationInput, ctx: ToolContext) -> ApplicationItem:
        """Update an owned Application record or raise ToolLookupError if missing."""
        stmt = (
            select(Application, Job)
            .join(Job, Application.job_id == Job.id)
            .where(Application.id == args.id, Application.user_id == ctx.user_id)
        )
        row = (await ctx.db.execute(stmt)).first()
        if row is None:
            raise ToolLookupError(
                f"Application '{args.id}' was not found for this user. "
                "Use list_applications to retrieve valid application IDs."
            )

        app_row, job_row = row
        _apply_updates(app_row, status=args.status, notes=args.notes, cover_letter=None)
        await ctx.db.flush()
        return _to_application_item(app_row, job_row)


def _apply_updates(
    app_row: Application,
    *,
    status: ApplicationStatus,
    notes: str | None,
    cover_letter: str | None,
) -> None:
    """Apply status/notes/cover_letter updates and set applied_at timestamp when applied."""
    now = utc_now()
    app_row.status = status.value
    if notes is not None:
        app_row.notes = notes
    if cover_letter is not None:
        app_row.cover_letter = cover_letter
    if status == ApplicationStatus.APPLIED and app_row.applied_at is None:
        app_row.applied_at = now
    app_row.updated_at = now


def _to_application_item(
    app_row: Application,
    job_row: Job,
    *,
    created: bool | None = None,
) -> ApplicationItem:
    """Convert joined Application + Job ORM rows into an ApplicationItem schema."""
    return ApplicationItem(
        id=app_row.id,
        job_id=job_row.id,
        job_external_id=job_row.external_id,
        job_title=job_row.title,
        company=job_row.company,
        location=job_row.location,
        status=ApplicationStatus(app_row.status),
        notes=app_row.notes,
        has_cover_letter=bool(app_row.cover_letter),
        applied_at=app_row.applied_at,
        created_at=app_row.created_at,
        updated_at=app_row.updated_at,
        created=created,
    )
