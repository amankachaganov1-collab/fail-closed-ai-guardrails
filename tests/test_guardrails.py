"""Automated pytest suite covering all fail-closed invariants."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ai_guardrails import (
    BudgetDeniedError,
    BudgetGate,
    DocumentEvidence,
    RiskEngine,
    RiskRule,
    RiskSeverity,
    RiskState,
    run_with_fallback,
)
from ai_guardrails.api import create_app


def _sample_engine() -> RiskEngine:
    return RiskEngine(
        required_artifacts=["title_extract", "ownership_deed"],
        rules=[
            RiskRule(
                rule_id="R-01",
                description="No active lien",
                severity=RiskSeverity.RED,
                predicate=lambda f: not bool(f.get("has_active_lien", False)),
            ),
            RiskRule(
                rule_id="Y-01",
                description="Cadastre area matches deed",
                severity=RiskSeverity.YELLOW,
                predicate=lambda f: bool(f.get("area_matches", True)),
            ),
        ],
    )


def test_missing_artifact_never_defaults_to_green() -> None:
    engine = _sample_engine()
    res = engine.evaluate(
        artifacts=[DocumentEvidence(artifact_id="ownership_deed", content_bytes=b"pdf-bytes")],
        facts={"has_active_lien": False, "area_matches": True},
    )
    assert res.state == RiskState.GRAY
    assert res.missing_artifacts == ["title_extract"]


def test_empty_rules_fail_closed_to_gray() -> None:
    engine = RiskEngine(required_artifacts=[], rules=[])
    res = engine.evaluate(artifacts=[], facts={})
    assert res.state == RiskState.GRAY


def test_confirmed_red_overrides_gray_incompleteness() -> None:
    engine = _sample_engine()
    res = engine.evaluate(
        artifacts=[],  # both mandatory docs missing -> would be GRAY
        facts={"has_active_lien": True},  # confirmed RED must never be hidden!
    )
    assert res.state == RiskState.RED
    assert len(res.failed_red_rules) == 1
    assert len(res.missing_artifacts) == 2


def test_low_ocr_confidence_triggers_yellow() -> None:
    engine = _sample_engine()
    res = engine.evaluate(
        artifacts=[
            DocumentEvidence(artifact_id="title_extract", content_bytes=b"a", ocr_confidence=0.95),
            DocumentEvidence(artifact_id="ownership_deed", content_bytes=b"b", ocr_confidence=0.62),
        ],
        facts={"has_active_lien": False, "area_matches": True},
    )
    assert res.state == RiskState.YELLOW
    assert res.low_confidence_artifacts == ["ownership_deed"]


def test_complete_verified_bundle_resolves_green_with_audit_digest() -> None:
    engine = _sample_engine()
    res = engine.evaluate(
        artifacts=[
            DocumentEvidence(artifact_id="title_extract", content_bytes=b"doc1", ocr_confidence=0.98),
            DocumentEvidence(artifact_id="ownership_deed", content_bytes=b"doc2", ocr_confidence=0.96),
        ],
        facts={"has_active_lien": False, "area_matches": True},
    )
    assert res.state == RiskState.GREEN
    assert len(res.audit_digest) == 64
    assert len(res.artifact_hashes) == 2


def test_budget_gate_defaults_to_zero_and_enforces_allowlist(tmp_path: Path) -> None:
    gate = BudgetGate(tmp_path / "budget.db", allowed_models={"deepseek-chat", "flux-dev-runpod"})

    # No grant -> fail-closed $0 denial
    with pytest.raises(BudgetDeniedError):
        gate.reserve(grant_id="job-1", model="deepseek-chat", estimated_usd=0.05)

    gate.set_grant("job-1", max_usd=1.00)

    # Disallowed model rejected even when budget exists
    with pytest.raises(BudgetDeniedError):
        gate.reserve(grant_id="job-1", model="unapproved-gpu-xl", estimated_usd=0.10)

    r1 = gate.reserve(grant_id="job-1", model="deepseek-chat", estimated_usd=0.60)
    assert r1.remaining_usd == pytest.approx(0.40)

    # Exceeding remaining ceiling fails atomically without mutating spend
    with pytest.raises(BudgetDeniedError):
        gate.reserve(grant_id="job-1", model="flux-dev-runpod", estimated_usd=0.50)

    r2 = gate.reserve(grant_id="job-1", model="flux-dev-runpod", estimated_usd=0.40)
    assert r2.remaining_usd == pytest.approx(0.0)


def test_timeout_fallback_triggers_on_slow_or_broken_llm() -> None:
    fast = run_with_fallback(
        llm_call=lambda: "LLM response",
        deterministic_fallback=lambda: "Rule template #42",
        timeout_seconds=1.0,
    )
    assert fast.used_fallback is False
    assert fast.value == "LLM response"

    slow = run_with_fallback(
        llm_call=lambda: (time.sleep(0.35), "too late")[1],
        deterministic_fallback=lambda: "Rule template #42",
        timeout_seconds=0.08,
    )
    assert slow.used_fallback is True
    assert slow.value == "Rule template #42"
    assert slow.fallback_reason == "timeout_exceeded_0.08s"

    broken = run_with_fallback(
        llm_call=lambda: (_ for _ in ()).throw(RuntimeError("upstream 503")),
        deterministic_fallback=lambda: "Rule template #42",
        timeout_seconds=1.0,
    )
    assert broken.used_fallback is True
    assert broken.fallback_reason == "llm_error:RuntimeError"


def test_fastapi_endpoints_fail_closed(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "api_budget.db")
    client = TestClient(app)

    assert client.get("/health").status_code == 200

    r_gray = client.post(
        "/v1/risk/evaluate",
        json={"artifacts": [{"artifact_id": "ownership_deed", "content": "ok"}], "facts": {}},
    )
    assert r_gray.status_code == 200
    assert r_gray.json()["state"] == "GRAY"

    r_denied = client.post(
        "/v1/budget/authorize",
        json={"grant_id": "gpu-run", "model": "flux-dev-runpod", "estimated_usd": 0.25},
    )
    assert r_denied.status_code == 402

    app.state.budget_gate.set_grant("gpu-run", max_usd=2.0)
    r_ok = client.post(
        "/v1/budget/authorize",
        json={"grant_id": "gpu-run", "model": "flux-dev-runpod", "estimated_usd": 0.25},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["reservation"]["remaining_usd"] == pytest.approx(1.75)
