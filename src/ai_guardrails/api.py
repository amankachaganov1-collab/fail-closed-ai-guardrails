"""Reference FastAPI service exposing the fail-closed risk engine and $0 budget gate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ai_guardrails.budget_gate import BudgetDeniedError, BudgetGate
from ai_guardrails.risk_engine import DocumentEvidence, RiskEngine, RiskRule, RiskSeverity


class RiskRequest(BaseModel):
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    facts: dict[str, Any] = Field(default_factory=dict)


class BudgetCheckRequest(BaseModel):
    grant_id: str = Field(min_length=1)
    model: str = Field(min_length=1)
    estimated_usd: float = Field(ge=0.0)


def create_app(db_path: Path | None = None) -> FastAPI:
    app = FastAPI(title="fail-closed-ai-guardrails", version="0.1.0")
    gate = BudgetGate(
        db_path or Path("guardrails_budget.db"),
        allowed_models={"deepseek-chat", "claude-sonnet", "flux-dev-runpod"},
    )
    engine = RiskEngine(
        required_artifacts=["title_extract", "ownership_deed"],
        rules=[
            RiskRule(
                rule_id="R-01",
                description="No active registry lien or arrest",
                severity=RiskSeverity.RED,
                predicate=lambda f: not bool(f.get("has_active_lien", False)),
            ),
            RiskRule(
                rule_id="Y-01",
                description="Owner name matches across submitted documents",
                severity=RiskSeverity.YELLOW,
                predicate=lambda f: bool(f.get("owner_name_matches", True)),
            ),
        ],
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/risk/evaluate")
    def evaluate_risk(body: RiskRequest) -> dict[str, Any]:
        docs = [
            DocumentEvidence(
                artifact_id=str(a.get("artifact_id", "")),
                content_bytes=str(a.get("content", "")).encode("utf-8"),
                ocr_confidence=a.get("ocr_confidence"),
            )
            for a in body.artifacts
            if a.get("artifact_id")
        ]
        res = engine.evaluate(artifacts=docs, facts=body.facts)
        return res.model_dump()

    @app.post("/v1/budget/authorize")
    def authorize_budget(body: BudgetCheckRequest) -> dict[str, Any]:
        try:
            reservation = gate.reserve(
                grant_id=body.grant_id,
                model=body.model,
                estimated_usd=body.estimated_usd,
            )
            return {"ok": True, "reservation": reservation.model_dump()}
        except BudgetDeniedError as exc:
            raise HTTPException(status_code=402, detail=str(exc)) from exc

    app.state.budget_gate = gate
    return app
