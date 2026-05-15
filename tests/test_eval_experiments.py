from __future__ import annotations

from src.eval.experiments import _run_strategies, _strategy_selection_to_cli


def test_strategy_selection_accepts_per_run_strategy_lists() -> None:
    assert _strategy_selection_to_cli(["baseline", "self-consistency"]) == "zero_shot,self_consistency"
    assert _run_strategies({"strategies": ["retrieval-verify"]}, ["zero_shot"]) == "retrieval_verify"
    assert _run_strategies({"strategy": "multi-step"}, None) == "reasoning_fallback"
    assert _run_strategies({}, ["zero_shot", "debate"]) == "zero_shot,debate"
