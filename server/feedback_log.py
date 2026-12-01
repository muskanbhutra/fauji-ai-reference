"""Feedback endpoints (steps 4 and 5 of the feedback / login plan).

POST /feedback           one record per vote (👍/👎): who, which answer (turn_id), the conversation up to that answer.
                         New: `skill` says which skill the answer came from ("patrol_planning", "aircraft", or none), so
                         follow-up questions in a skill chat are logged and can be told apart. The patrol plan itself is
                         never sent here and never stored.
POST /feedback/details   the thumbs-down form: the reasons ticked and the comment, a SECOND record with the same turn_id.
                         It does not repeat the conversation. Written to its own file, one line per submission.

Both identify the caller from the sign-in check (auth.current_user), never from the request body.
Review: join chatbot_log.jsonl, chatbot_feedback.jsonl and chatbot_feedback_details.jsonl on turn_id.
"""
from typing import List, Optional

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel

import auth

SKILLS = ("patrol_planning", "aircraft")          # the only skill labels accepted
REASONS = ("wrong", "outdated", "not_relevant", "incomplete", "repeats", "sources", "other")
MAX_COMMENT = 2000
MAX_TURN_ID = 64


class Message(BaseModel):
    role: str       # "user" or "assistant"
    content: str


class FeedbackRequest(BaseModel):
    turn_id: str
    messages: List[Message]
    vote: str                      # "up" or "down"
    comment: Optional[str] = None
    with_document: bool = False    # the answer used an uploaded file: the conversation is not stored
    skill: Optional[str] = None    # "patrol_planning" | "aircraft" | None


class DetailsRequest(BaseModel):
    turn_id: str
    reasons: List[str] = []
    comment: Optional[str] = None


def clean_details(reasons, comment):
    """Validated (reasons, comment). Raises HTTPException(400) for unknown reasons or an empty form."""
    unknown = [r for r in reasons if r not in REASONS]
    if unknown:
        raise HTTPException(status_code=400, detail="unknown reason: " + ", ".join(str(u)[:40] for u in unknown))
    seen = []
    for r in reasons:
        if r not in seen:
            seen.append(r)
    text = (comment or "").strip()[:MAX_COMMENT]
    if not seen and not text:
        raise HTTPException(status_code=400, detail="nothing to save: tick a reason or write a comment")
    return seen, (text or None)


def make_feedback_router(check_key, log, vote_log, details_log, model_name):
    router = APIRouter()

    @router.post("/feedback")
    def feedback(req: FeedbackRequest, x_api_key: str = Header(default=None)):
        check_key(x_api_key)
        if req.vote not in ("up", "down"):
            raise HTTPException(status_code=400, detail="vote must be 'up' or 'down'")
        if req.skill is not None and req.skill not in SKILLS:
            raise HTTPException(status_code=400, detail="unknown skill")
        log(vote_log, {"turn_id": req.turn_id, "vote": req.vote, "comment": req.comment,
                       "user": auth.current_user.get(),     # the verified Gmail address ("api-key" for the old shared key)
                       "model": model_name, "with_document": req.with_document, "skill": req.skill,
                       "messages": None if req.with_document else
                       [{"role": m.role, "content": m.content} for m in req.messages]})
        return {"status": "ok"}

    @router.post("/feedback/details")
    def feedback_details(req: DetailsRequest, x_api_key: str = Header(default=None)):
        check_key(x_api_key)
        if not req.turn_id or len(req.turn_id) > MAX_TURN_ID:
            raise HTTPException(status_code=400, detail="bad turn_id")
        reasons, comment = clean_details(req.reasons, req.comment)
        log(details_log, {"turn_id": req.turn_id, "user": auth.current_user.get(), "reasons": reasons,
                          "comment": comment, "model": model_name})
        return {"status": "ok"}

    return router
