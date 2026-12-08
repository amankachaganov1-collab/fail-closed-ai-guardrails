"""Deterministic 4-state fail-closed risk engine (RED / YELLOW / GRAY / GREEN)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

from pydantic import BaseModel, Field


class RiskState(str, Enum):
    RED = "RED"
    YELLOW = "YELLOW"
    GRAY = "GRAY"
    GREEN = "GREEN"


class RiskSeverity(str, Enum):
    RED = "RED"
    YELLOW = "YELLOW"


class DocumentEvidence(BaseModel):
    artifact_id: str = Field(min_length=1)
    content_bytes: bytes = Field(default=b"", repr=False)
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    def sha256(self) -> str:
        return hashlib.sha256(self.content_bytes).hexdigest()


@dataclass(frozen=True)
class RiskRule:
    rule_id: str
    description: str
    severity: RiskSeverity
    predicate: Callable[[dict[str, Any]], bool]


class RiskEvaluation(BaseModel):
    state: RiskState
    missing_artifacts: list[str] = Field(default_factory=list)
    failed_red_rules: list[str] = Field(default_factory=list)
    failed_yellow_rules: list[str] = Field(default_factory=list)
    low_confidence_artifacts: list[str] = Field(default_factory=list)
    artifact_hashes: dict[str, str] = Field(default_factory=dict)
    audit_digest: str
    summary: str


class RiskEngine:
    """Fail-closed verification engine with strict precedence: RED > GRAY > YELLOW > GREEN.

    Invariants:
    1. Empty rule sets NEVER resolve to GREEN (fail-closed -> GRAY).
    2. Missing required artifacts NEVER average into GREEN (-> GRAY).
    3. Confirmed RED findings are NEVER masked by GRAY incompleteness (RED overrides GRAY).
    4. Low OCR confidence escalates to YELLOW for human verification.
    """

    def __init__(
        self,
        *,
        required_artifacts: list[str],
        rules: list[RiskRule],
        min_ocr_confidence: float = 0.85,
    ) -> None:
        self.required_artifacts = list(dict.fromkeys(required_artifacts))
        self.rules = list(rules)
        self.min_ocr_confidence = min_ocr_confidence

    def evaluate(
        self,
        *,
        artifacts: list[DocumentEvidence],
        facts: dict[str, Any],
    ) -> RiskEvaluation:
        by_id = {a.artifact_id: a for a in artifacts}
        artifact_hashes = {aid: by_id[aid].sha256() for aid in sorted(by_id)}
        missing = [req for req in self.required_artifacts if req not in by_id]
        low_ocr = [
            a.artifact_id
            for a in artifacts
            if a.ocr_confidence is not None and a.ocr_confidence < self.min_ocr_confidence
        ]

        failed_red: list[str] = []
        failed_yellow: list[str] = []
        for rule in self.rules:
            passed = False
            try:
                passed = bool(rule.predicate(facts))
            except Exception:
                passed = False
            if not passed:
                msg = f"{rule.rule_id}: {rule.description}"
                if rule.severity == RiskSeverity.RED:
                    failed_red.append(msg)
                else:
                    failed_yellow.append(msg)

        # Strict fail-closed precedence: RED > GRAY > YELLOW > GREEN
        if failed_red:
            state = RiskState.RED
            summary = f"Blocked: {len(failed_red)} confirmed RED violation(s) detected."
        elif not self.rules or missing:
            state = RiskState.GRAY
            if not self.rules:
                summary = "Halted (fail-closed): rule set is empty and cannot resolve to GREEN."
            else:
                summary = f"Halted: missing mandatory evidence ({', '.join(missing)})."
        elif failed_yellow or low_ocr:
            state = RiskState.YELLOW
            summary = "Human verification required due to warning rule or low OCR confidence."
        else:
            state = RiskState.GREEN
            summary = "All mandatory documents verified and deterministic rules satisfied."

        digest_payload = json.dumps(
            {
                "state": state.value,
                "artifact_hashes": artifact_hashes,
                "missing": missing,
                "failed_red": failed_red,
                "failed_yellow": failed_yellow,
                "low_ocr": sorted(low_ocr),
            },
            sort_keys=True,
        ).encode("utf-8")
        audit_digest = hashlib.sha256(digest_payload).hexdigest()

        return RiskEvaluation(
            state=state,
            missing_artifacts=missing,
            failed_red_rules=failed_red,
            failed_yellow_rules=failed_yellow,
            low_confidence_artifacts=sorted(low_ocr),
            artifact_hashes=artifact_hashes,
            audit_digest=audit_digest,
            summary=summary,
        )
