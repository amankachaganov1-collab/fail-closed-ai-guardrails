"""SQLite-backed $0 no-spend budget authorization gate for GPU and LLM workloads."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel


class BudgetDeniedError(RuntimeError):
    """Raised when a job violates the $0 default cap, ceiling, or model allowlist."""


class BudgetReservation(BaseModel):
    grant_id: str
    model: str
    reserved_usd: float
    remaining_usd: float


class BudgetGate:
    """Enforces explicit pre-authorized spend grants and model allowlists before execution."""

    def __init__(self, db_path: Path, *, allowed_models: set[str] | None = None) -> None:
        self.db_path = db_path
        self.allowed_models = {m.strip() for m in (allowed_models or set()) if m.strip()}
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS budget_authorizations (
                    grant_id TEXT PRIMARY KEY,
                    max_usd REAL NOT NULL CHECK (max_usd >= 0.0),
                    spent_usd REAL NOT NULL DEFAULT 0.0 CHECK (spent_usd >= 0.0),
                    active INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def set_grant(self, grant_id: str, max_usd: float, *, active: bool = True) -> None:
        if max_usd < 0:
            raise ValueError("max_usd must be >= 0")
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO budget_authorizations (grant_id, max_usd, spent_usd, active, updated_at)
                VALUES (?, ?, 0.0, ?, ?)
                ON CONFLICT(grant_id) DO UPDATE SET
                    max_usd = excluded.max_usd,
                    active = excluded.active,
                    updated_at = excluded.updated_at
                """,
                (grant_id, float(max_usd), 1 if active else 0, now),
            )

    def reserve(self, *, grant_id: str, model: str, estimated_usd: float) -> BudgetReservation:
        """Atomically verify allowlist + ceiling and reserve budget before calling an external GPU/LLM."""
        if estimated_usd < 0:
            raise BudgetDeniedError("Negative spend estimate is invalid.")
        if self.allowed_models and model not in self.allowed_models:
            raise BudgetDeniedError(f"Model '{model}' is not in the explicit model allowlist.")

        now = datetime.now(timezone.utc).isoformat()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT max_usd, spent_usd, active FROM budget_authorizations WHERE grant_id = ?",
                (grant_id,),
            ).fetchone()
            if row is None or not row["active"]:
                conn.execute("ROLLBACK")
                raise BudgetDeniedError(
                    f"No active budget authorization for '{grant_id}' (fail-closed $0 default)."
                )
            new_spent = round(float(row["spent_usd"]) + float(estimated_usd), 6)
            max_usd = float(row["max_usd"])
            if new_spent > max_usd:
                conn.execute("ROLLBACK")
                raise BudgetDeniedError(
                    f"Budget ceiling exceeded for '{grant_id}': requested ${estimated_usd:.4f}, "
                    f"remaining ${max(0.0, max_usd - float(row['spent_usd'])):.4f}."
                )
            conn.execute(
                "UPDATE budget_authorizations SET spent_usd = ?, updated_at = ? WHERE grant_id = ?",
                (new_spent, now, grant_id),
            )
            conn.execute("COMMIT")
            return BudgetReservation(
                grant_id=grant_id,
                model=model,
                reserved_usd=round(float(estimated_usd), 6),
                remaining_usd=round(max_usd - new_spent, 6),
            )
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
