# fail-closed-ai-guardrails

**Deterministic Python guardrails for production AI workflows — so missing data, runaway GPU/LLM bills, and model timeouts never silently break your system.**

> Built by [Aman Kachaganov](https://aman-cv-sandy.vercel.app/) — Forward Deployed AI Engineer & Systems Architect ([LinkedIn](https://www.linkedin.com/in/aman-kachaganov/) · [Threads](https://www.threads.com/@amancre.ai) · [X](https://x.com/amankachaganov)).

Most AI prototypes fail in production for boring systems reasons, not prompt wording:
1. **Missing evidence silently defaults to "OK" (`GREEN`)** instead of halting for human review.
2. **Autonomous agents trigger unbounded LLM/GPU spend** with no pre-execution authorization table.
3. **Slow LLM calls block critical user or payment flows** without a hard wall-clock cutoff and deterministic fallback.

`fail-closed-ai-guardrails` implements three lightweight, zero-framework Python 3.12 + Pydantic v2 + SQLite primitives that drop cleanly into any FastAPI or worker backend.

---

## Architecture

```mermaid
flowchart LR
    A[Incoming Case / Job] --> B["1. RiskEngine (RED / YELLOW / GRAY / GREEN)"]
    B -->|Missing evidence or empty rules| G[GRAY: Halt & Route to Human]
    B -->|Confirmed hard violation| R[RED: Block Even If Incomplete]
    B -->|All checks satisfied| C["2. BudgetGate ($0 Default Lock)"]
    C -->|No pre-authorized budget / disallowed model| X[402 BudgetDeniedError]
    C -->|Authorized & reserved atomically| D["3. TimeoutFallback (Hard Cutoff)"]
    D -->|LLM > timeout or error| F[Deterministic Rule Fallback]
    D -->|Within SLA| OK[Verified Result + Audit Hash]
```

---

## 1. Deterministic 4-State Risk Engine (`RED / YELLOW / GRAY / GREEN`)

Hard invariants enforced in [`src/ai_guardrails/risk_engine.py`](src/ai_guardrails/risk_engine.py):
- **Empty rule sets never resolve to `GREEN`** — fail-closed into `GRAY`.
- **Missing mandatory artifacts never average into `GREEN`** — missing inputs force `GRAY`.
- **Confirmed `RED` risks are never masked by `GRAY` incompleteness** — `RED` always wins precedence.
- Every evaluation computes a deterministic **SHA-256 audit digest** of the evaluated inputs.

```python
from ai_guardrails import DocumentEvidence, RiskEngine, RiskRule, RiskSeverity

engine = RiskEngine(
    required_artifacts=["title_extract", "ownership_deed"],
    rules=[
        RiskRule(
            rule_id="R-01",
            description="No active registry lien",
            severity=RiskSeverity.RED,
            predicate=lambda facts: not facts.get("has_active_lien", False),
        )
    ],
)

result = engine.evaluate(
    artifacts=[DocumentEvidence(artifact_id="ownership_deed", content_bytes=b"deed-pdf")],
    facts={"has_active_lien": False},
)
assert result.state.value == "GRAY"  # title_extract is missing -> never GREEN
```

---

## 2. `$0` No-Spend Budget Authorization Gate (`BudgetGate`)

Backed by SQLite (`budget_authorizations` table) in [`src/ai_guardrails/budget_gate.py`](src/ai_guardrails/budget_gate.py):
- Defaults to **`$0.00` allowed spend** unless an explicit authorization grant exists.
- Enforces an explicit **model allowlist** so workflows cannot silently escalate to expensive GPU/frontier models.
- Reserves spend atomically inside a SQLite transaction before any external API/GPU call fires.

---

## 3. Hard Wall-Clock LLM Timeout Fallback (`run_with_fallback`)

Implemented in [`src/ai_guardrails/timeout_fallback.py`](src/ai_guardrails/timeout_fallback.py):
- Isolates non-critical LLM rewriting behind a strict wall-clock cutoff (e.g. `5.0s`).
- Automatically falls back to a deterministic rule engine on timeout or API error, recording `used_fallback`, `fallback_reason`, and `elapsed_ms`.

---

## Quickstart & Tests

```bash
pip install -e ".[dev]"
pytest -v
```

Run the included FastAPI reference server:

```bash
uvicorn ai_guardrails.api:create_app --factory --reload
```

Endpoints:
- `GET /health`
- `POST /v1/risk/evaluate`
- `POST /v1/budget/authorize`

---

## License

MIT
