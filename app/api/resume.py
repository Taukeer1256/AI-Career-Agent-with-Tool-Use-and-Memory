"""Resume upload and retrieval endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.tools.parse_resume import (
    MIN_RESUME_TEXT_CHARS,
    ResumeExtractionError,
    ResumeParseError,
    extract_text_from_upload,
    normalize_resume_text,
    parse_resume_with_llm,
    save_user_resume,
)
from app.api.deps import get_current_user, get_llm_provider, verify_api_key
from app.db.models import Resume as ResumeORM
from app.db.models import User
from app.db.session import get_db
from app.llm.base import LLMProvider
from app.rate_limit import check_rate_limit
from app.schemas.resume import Resume, ResumeTextRequest, ResumeUploadResponse

router = APIRouter(
    tags=["resume"],
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)


@router.post(
    "/resume",
    response_model=ResumeUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a PDF or text resume and parse it into structured JSON",
)
async def upload_resume(
    request: Request,
    file: UploadFile | None = File(default=None),
    resume_text: str | None = Form(default=None),
    db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
    llm: LLMProvider = Depends(get_llm_provider),
) -> ResumeUploadResponse:
    """Extract text from an uploaded PDF/text file (or text payload) and parse with Claude."""
    filename: str | None = None
    content_type: str | None = None
    extracted_text: str | None = None

    if file is not None:
        raw_bytes = await file.read()
        filename = file.filename
        try:
            extracted_text, content_type = extract_text_from_upload(
                filename=file.filename,
                content_type=file.content_type,
                data=raw_bytes,
            )
        except ResumeExtractionError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
    elif resume_text is not None:
        extracted_text = normalize_resume_text(resume_text)
        filename = "pasted_resume.txt"
        content_type = "text/plain"
    elif (request.headers.get("content-type") or "").lower().startswith("application/json"):
        try:
            body = await request.json()
            parsed_req = ResumeTextRequest.model_validate(body)
        except (ValueError, ValidationError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid JSON resume payload: {exc}",
            ) from exc
        extracted_text = normalize_resume_text(parsed_req.resume_text)
        filename = parsed_req.filename
        content_type = "text/plain"
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either a PDF/text `file`, a `resume_text` form field, or JSON body.",
        )

    if len(extracted_text) < MIN_RESUME_TEXT_CHARS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Resume text must be at least {MIN_RESUME_TEXT_CHARS} characters.",
        )

    try:
        parsed_resume = await parse_resume_with_llm(resume_text=extracted_text, llm=llm)
    except ResumeParseError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    resume_row = await save_user_resume(
        db=db,
        user_id=user.id,
        raw_text=extracted_text,
        parsed=parsed_resume,
        filename=filename,
        content_type=content_type,
    )
    await db.commit()
    await db.refresh(resume_row)

    return ResumeUploadResponse(
        resume_id=resume_row.id,
        filename=resume_row.filename,
        content_type=resume_row.content_type,
        parsed=parsed_resume,
        raw_text_length=len(resume_row.raw_text),
        is_active=resume_row.is_active,
        created_at=resume_row.created_at,
    )


@router.get(
    "/resume",
    response_model=ResumeUploadResponse,
    summary="Retrieve the authenticated user's active parsed resume",
)
async def get_active_resume(
    db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
) -> ResumeUploadResponse:
    """Return the user's currently active resume and parsed JSON."""
    stmt = (
        select(ResumeORM)
        .where(ResumeORM.user_id == user.id, ResumeORM.is_active.is_(True))
        .order_by(ResumeORM.created_at.desc())
        .limit(1)
    )
    resume_row = (await db.execute(stmt)).scalar_one_or_none()
    if resume_row is None or resume_row.parsed_data is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active parsed resume found for this user.",
        )

    return ResumeUploadResponse(
        resume_id=resume_row.id,
        filename=resume_row.filename,
        content_type=resume_row.content_type,
        parsed=Resume.model_validate(resume_row.parsed_data),
        raw_text_length=len(resume_row.raw_text),
        is_active=resume_row.is_active,
        created_at=resume_row.created_at,
    )
