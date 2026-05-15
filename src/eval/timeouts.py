from __future__ import annotations

import multiprocessing as mp
from queue import Empty
from typing import Any, Callable


def _worker(result_queue: mp.Queue, target: Callable[..., dict[str, object]], kwargs: dict[str, object]) -> None:
    try:
        payload = target(**kwargs)
    except Exception as exc:
        payload = {
            "status": "error",
            "reason": str(exc),
            "error_type": type(exc).__name__,
        }
    result_queue.put(payload)


def run_with_hard_timeout(
    *,
    target: Callable[..., dict[str, object]],
    kwargs: dict[str, object] | None = None,
    timeout_s: float,
) -> dict[str, object]:
    call_kwargs = dict(kwargs or {})
    if timeout_s <= 0:
        return target(**call_kwargs)

    mp_context = mp.get_context("spawn")
    result_queue = mp_context.Queue(maxsize=1)
    process = mp_context.Process(target=_worker, kwargs={"result_queue": result_queue, "target": target, "kwargs": call_kwargs})
    process.start()
    process.join(timeout=timeout_s)

    if process.is_alive():
        process.terminate()
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        result_queue.close()
        result_queue.join_thread()
        return {
            "status": "skipped",
            "reason": f"Hard example timeout after {timeout_s:.2f}s",
            "stage": "process_timeout",
            "elapsed_s": timeout_s,
            "timeout_s": timeout_s,
        }

    try:
        payload = result_queue.get(timeout=1)
    except Empty:
        payload = {
            "status": "error",
            "reason": f"Worker exited with code {process.exitcode} and returned no payload.",
            "error_type": "WorkerExitError",
        }
    finally:
        result_queue.close()
        result_queue.join_thread()

    return payload
