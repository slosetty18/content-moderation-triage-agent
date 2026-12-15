"""FastAPI service.  Run:  uvicorn app.main:app --reload"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app import db, llm
from app.triage import get_policies, triage


class TriageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=5000)


class TriageResponse(BaseModel):
    categories: list[str]
    action: str
    confidence: float
    scores: dict[str, float]
    policy_cited: str
    rationale: str
    show_support_resources: bool
    rule_reasons: list[str]
    pii_masked: list[str]
    injection_flag: bool
    policies_used: list[str]
    latency_s: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_policies()  # load the policy files once at startup
    yield


app = FastAPI(title="Content Moderation Triage Agent", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health():
    try:
        with db.connect() as conn:
            chunks = conn.execute("SELECT count(*) FROM policy_chunks").fetchone()[0]
        db_ok = True
    except Exception:
        db_ok, chunks = False, 0
    return {"database": db_ok, "policy_chunks": chunks, "ollama": llm.is_up()}


@app.post("/triage", response_model=TriageResponse)
def triage_message(req: TriageRequest):
    try:
        return triage(req.message)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Triage failed: {type(e).__name__}")
