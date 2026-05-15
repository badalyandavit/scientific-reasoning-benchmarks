from __future__ import annotations

import json

from src.orchestration.builtin_tools import CalculatorTool
from src.orchestration.deterministic_tools import ToolFileCache, ToolRegistry
from src.orchestration.schemas import OrchestrationState


def test_calculator_uses_cache(tmp_path) -> None:
    registry = ToolRegistry(cache=ToolFileCache(tmp_path / "tools"))

    first = registry.execute(tool_name="calculator", tool_args={"expression": "2 + 2 * 3"})
    second = registry.execute(tool_name="calculator", tool_args={"expression": "2 + 2 * 3"})

    assert first.success is True
    assert first.result_text == "8"
    assert first.from_cache is False
    assert second.success is True
    assert second.result_text == "8"
    assert second.from_cache is True


def test_calculator_normalizes_power_abs_and_divides_alias() -> None:
    registry = ToolRegistry(cache=None)

    power_result = registry.execute(tool_name="calculator", tool_args={"expression": "5^2"})
    abs_result = registry.execute(tool_name="calculator", tool_args={"expression": "abs(-12) % 3 == 0"})
    divides_result = registry.execute(
        tool_name="calculator",
        tool_args={"expression": "3 divides 0 (coefficient of x^1)"},
    )

    assert power_result.success is True
    assert power_result.result_text == "25"
    assert abs_result.success is True
    assert abs_result.result_text == "True"
    assert divides_result.success is True
    assert divides_result.result_text == "True"


def test_calculator_rejects_giant_power_before_expansion() -> None:
    registry = ToolRegistry(cache=None)

    dangerous = registry.execute(tool_name="calculator", tool_args={"expression": "10**(10**10) % 7"})
    normal = registry.execute(tool_name="calculator", tool_args={"expression": "10**10 % 7"})

    assert dangerous.success is False
    assert dangerous.failure_class == "invalid_tool_call"
    assert dangerous.error is not None
    assert "Power exponent is too large" in dangerous.error
    assert dangerous.rewrite_hint is not None
    assert "modular arithmetic" in dangerous.rewrite_hint
    assert normal.success is True
    assert normal.result_text == "4"


def test_legacy_calculator_rejects_giant_power_before_expansion() -> None:
    state = OrchestrationState(question="calc: 10**(10**10) % 7")

    result = CalculatorTool().run(state)

    assert result.success is False
    assert result.error is not None
    assert "Power exponent is too large" in result.error


def test_micro_tools_json_query_and_polynomial_payload() -> None:
    registry = ToolRegistry(cache=None)

    gcd_result = registry.execute(tool_name="gcd", tool_args={"a": 63, "b": 100})
    inverse_result = registry.execute(tool_name="mod_inverse", tool_args={"a": 3, "m": 11})
    divides_result = registry.execute(tool_name="divides", tool_args={"p": 9, "n": 12})
    wildcard_result = registry.execute(
        tool_name="json_query",
        tool_args={"json_text": '{"a":{"b":[{"c":7},{"c":8}]}}', "path": "a.b.*.c"},
    )
    polynomial_result = registry.execute(
        tool_name="parse_polynomial_coeffs",
        tool_args={"expression": "x^3 - 12*x + 5"},
    )

    assert gcd_result.success is True
    assert gcd_result.result_text == "1"
    assert inverse_result.success is True
    assert inverse_result.result_text == "4"
    assert divides_result.success is True
    assert divides_result.result_text == "False"
    assert wildcard_result.success is True
    assert json.loads(wildcard_result.result_text) == [7, 8]

    polynomial_payload = json.loads(polynomial_result.result_text)
    assert polynomial_payload["degree"] == 3
    assert polynomial_payload["coefficients_by_degree"] == {"0": 5, "1": -12, "2": 0, "3": 1}
    assert polynomial_payload["coefficients_desc"] == [1, 0, -12, 5]


def test_invalid_calculator_call_has_actionable_hint() -> None:
    registry = ToolRegistry(cache=None)

    result = registry.execute(tool_name="calculator", tool_args={"expression": "gcd(63,100)"})

    assert result.success is False
    assert result.failure_class == "invalid_tool_call"
    assert result.error == "calculator does not support gcd(...). Use tool gcd with integer args {a, b}."
    assert result.rewrite_hint == "Rewrite this as tool_name='gcd' with tool_args={'a': ..., 'b': ...}."


def test_set_compare_includes_richer_fields() -> None:
    registry = ToolRegistry(cache=None)

    compare = registry.execute(
        tool_name="set_compare",
        tool_args={"items_a": ["x", "y", "z"], "items_b": ["y", "z", "w"]},
    )

    compare_payload = json.loads(compare.result_text)
    assert compare_payload["intersection"] == ["y", "z"]
    assert compare_payload["jaccard"] == 0.5


def test_science_subject_tools_cover_biology_and_chemistry() -> None:
    registry = ToolRegistry(cache=None)

    carbon = registry.execute(tool_name="periodic_table_lookup", tool_args={"query": "carbon"})
    glucose = registry.execute(tool_name="molecular_weight", tool_args={"formula": "C6H12O6"})
    protein = registry.execute(tool_name="codon_translate", tool_args={"sequence": "ATGGAAUAA", "stop_at_stop": True})
    cross = registry.execute(tool_name="mendelian_cross", tool_args={"parent_a": "Aa", "parent_b": "Aa"})

    carbon_payload = json.loads(carbon.result_text)
    glucose_payload = json.loads(glucose.result_text)
    protein_payload = json.loads(protein.result_text)
    cross_payload = json.loads(cross.result_text)

    assert carbon.success is True
    assert carbon_payload["symbol"] == "C"
    assert glucose.success is True
    assert glucose_payload["atom_counts"] == {"C": 6, "H": 12, "O": 6}
    assert round(glucose_payload["molar_mass_g_per_mol"], 3) == 180.156
    assert protein.success is True
    assert protein_payload["amino_acids"] == "ME"
    assert protein_payload["codons"][0]["name"] == "methionine"
    assert cross.success is True
    assert cross_payload["genotype_counts"] == {"AA": 1, "Aa": 2, "aa": 1}
    assert cross_payload["phenotype_ratios"] == {"dominant": "3/4", "recessive": "1/4"}


def test_logic_physics_and_statistics_subject_tools() -> None:
    registry = ToolRegistry(cache=None)

    logic = registry.execute(tool_name="truth_table", tool_args={"expression": "(P and Q) -> P"})
    converted = registry.execute(tool_name="unit_convert", tool_args={"value": 1, "from_unit": "atm", "to_unit": "kPa"})
    stats = registry.execute(tool_name="statistics_summary", tool_args={"values": [1, 2, 3, 4]})

    logic_payload = json.loads(logic.result_text)
    converted_payload = json.loads(converted.result_text)
    stats_payload = json.loads(stats.result_text)

    assert logic.success is True
    assert logic_payload["classification"] == "tautology"
    assert converted.success is True
    assert round(converted_payload["converted_value"], 3) == 101.325
    assert stats.success is True
    assert stats_payload["mean"] == 2.5
    assert stats_payload["median"] == 2.5
    assert round(stats_payload["sample_variance"], 6) == round(5 / 3, 6)
