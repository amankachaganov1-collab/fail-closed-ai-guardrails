"""Hard wall-clock timeout wrapper isolating non-critical LLM calls behind deterministic fallbacks."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Callable, Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T")


class FallbackResult(BaseModel, Generic[T]):
    value: T
    used_fallback: bool
    fallback_reason: str | None = None
    elapsed_ms: float


def run_with_fallback(
    *,
    llm_call: Callable[[], T],
    deterministic_fallback: Callable[[], T],
    timeout_seconds: float = 5.0,
) -> FallbackResult[T]:
    """Run an LLM callable with a strict wall-clock deadline; fall back cleanly on timeout or error."""
    started = time.perf_counter()
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(llm_call)
    try:
        output = future.result(timeout=timeout_seconds)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return FallbackResult(value=output, used_fallback=False, elapsed_ms=elapsed_ms)
    except FuturesTimeoutError:
        future.cancel()
        fallback_val = deterministic_fallback()
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return FallbackResult(
            value=fallback_val,
            used_fallback=True,
            fallback_reason=f"timeout_exceeded_{timeout_seconds}s",
            elapsed_ms=elapsed_ms,
        )
    except Exception as exc:
        fallback_val = deterministic_fallback()
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return FallbackResult(
            value=fallback_val,
            used_fallback=True,
            fallback_reason=f"llm_error:{type(exc).__name__}",
            elapsed_ms=elapsed_ms,
        )
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
