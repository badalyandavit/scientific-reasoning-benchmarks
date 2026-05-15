from __future__ import annotations

import time

from src.eval.timeouts import run_with_hard_timeout


def _return_payload(value: int) -> dict[str, object]:
    return {"status": "ok", "value": value}


def _sleep_payload(seconds: float) -> dict[str, object]:
    time.sleep(seconds)
    return {"status": "ok"}


def test_run_with_hard_timeout_returns_payload_and_skips_timeout() -> None:
    ok = run_with_hard_timeout(target=_return_payload, kwargs={"value": 7}, timeout_s=5.0)
    timed_out = run_with_hard_timeout(target=_sleep_payload, kwargs={"seconds": 2.0}, timeout_s=0.1)

    assert ok == {"status": "ok", "value": 7}
    assert timed_out["status"] == "skipped"
    assert timed_out["stage"] == "process_timeout"
