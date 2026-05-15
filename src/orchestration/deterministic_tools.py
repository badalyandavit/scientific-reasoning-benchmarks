from __future__ import annotations

import ast
import json
import math
import re
import threading
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.utils.io import write_json_atomic


_ELEMENTS: dict[str, dict[str, object]] = {
    "H": {"atomic_number": 1, "symbol": "H", "name": "hydrogen", "atomic_mass": 1.008, "category": "nonmetal"},
    "He": {"atomic_number": 2, "symbol": "He", "name": "helium", "atomic_mass": 4.0026, "category": "noble_gas"},
    "Li": {"atomic_number": 3, "symbol": "Li", "name": "lithium", "atomic_mass": 6.94, "category": "alkali_metal"},
    "Be": {"atomic_number": 4, "symbol": "Be", "name": "beryllium", "atomic_mass": 9.0122, "category": "alkaline_earth_metal"},
    "B": {"atomic_number": 5, "symbol": "B", "name": "boron", "atomic_mass": 10.81, "category": "metalloid"},
    "C": {"atomic_number": 6, "symbol": "C", "name": "carbon", "atomic_mass": 12.011, "category": "nonmetal"},
    "N": {"atomic_number": 7, "symbol": "N", "name": "nitrogen", "atomic_mass": 14.007, "category": "nonmetal"},
    "O": {"atomic_number": 8, "symbol": "O", "name": "oxygen", "atomic_mass": 15.999, "category": "nonmetal"},
    "F": {"atomic_number": 9, "symbol": "F", "name": "fluorine", "atomic_mass": 18.998, "category": "halogen"},
    "Ne": {"atomic_number": 10, "symbol": "Ne", "name": "neon", "atomic_mass": 20.180, "category": "noble_gas"},
    "Na": {"atomic_number": 11, "symbol": "Na", "name": "sodium", "atomic_mass": 22.990, "category": "alkali_metal"},
    "Mg": {"atomic_number": 12, "symbol": "Mg", "name": "magnesium", "atomic_mass": 24.305, "category": "alkaline_earth_metal"},
    "Al": {"atomic_number": 13, "symbol": "Al", "name": "aluminum", "atomic_mass": 26.982, "category": "post_transition_metal"},
    "Si": {"atomic_number": 14, "symbol": "Si", "name": "silicon", "atomic_mass": 28.085, "category": "metalloid"},
    "P": {"atomic_number": 15, "symbol": "P", "name": "phosphorus", "atomic_mass": 30.974, "category": "nonmetal"},
    "S": {"atomic_number": 16, "symbol": "S", "name": "sulfur", "atomic_mass": 32.06, "category": "nonmetal"},
    "Cl": {"atomic_number": 17, "symbol": "Cl", "name": "chlorine", "atomic_mass": 35.45, "category": "halogen"},
    "Ar": {"atomic_number": 18, "symbol": "Ar", "name": "argon", "atomic_mass": 39.948, "category": "noble_gas"},
    "K": {"atomic_number": 19, "symbol": "K", "name": "potassium", "atomic_mass": 39.098, "category": "alkali_metal"},
    "Ca": {"atomic_number": 20, "symbol": "Ca", "name": "calcium", "atomic_mass": 40.078, "category": "alkaline_earth_metal"},
    "Fe": {"atomic_number": 26, "symbol": "Fe", "name": "iron", "atomic_mass": 55.845, "category": "transition_metal"},
    "Cu": {"atomic_number": 29, "symbol": "Cu", "name": "copper", "atomic_mass": 63.546, "category": "transition_metal"},
    "Zn": {"atomic_number": 30, "symbol": "Zn", "name": "zinc", "atomic_mass": 65.38, "category": "transition_metal"},
    "Br": {"atomic_number": 35, "symbol": "Br", "name": "bromine", "atomic_mass": 79.904, "category": "halogen"},
    "Ag": {"atomic_number": 47, "symbol": "Ag", "name": "silver", "atomic_mass": 107.8682, "category": "transition_metal"},
    "I": {"atomic_number": 53, "symbol": "I", "name": "iodine", "atomic_mass": 126.904, "category": "halogen"},
    "Ba": {"atomic_number": 56, "symbol": "Ba", "name": "barium", "atomic_mass": 137.327, "category": "alkaline_earth_metal"},
    "Au": {"atomic_number": 79, "symbol": "Au", "name": "gold", "atomic_mass": 196.967, "category": "transition_metal"},
    "Hg": {"atomic_number": 80, "symbol": "Hg", "name": "mercury", "atomic_mass": 200.592, "category": "transition_metal"},
    "Pb": {"atomic_number": 82, "symbol": "Pb", "name": "lead", "atomic_mass": 207.2, "category": "post_transition_metal"},
}
_ELEMENTS_BY_NAME = {str(item["name"]).casefold(): item for item in _ELEMENTS.values()}
_ELEMENTS_BY_NUMBER = {int(item["atomic_number"]): item for item in _ELEMENTS.values()}
_ATOMIC_MASSES = {symbol: float(item["atomic_mass"]) for symbol, item in _ELEMENTS.items()}

_CODON_TABLE = {
    "UUU": "F", "UUC": "F", "UUA": "L", "UUG": "L",
    "UCU": "S", "UCC": "S", "UCA": "S", "UCG": "S",
    "UAU": "Y", "UAC": "Y", "UAA": "*", "UAG": "*",
    "UGU": "C", "UGC": "C", "UGA": "*", "UGG": "W",
    "CUU": "L", "CUC": "L", "CUA": "L", "CUG": "L",
    "CCU": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAU": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "CGU": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AUU": "I", "AUC": "I", "AUA": "I", "AUG": "M",
    "ACU": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAU": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "AGU": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GUU": "V", "GUC": "V", "GUA": "V", "GUG": "V",
    "GCU": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAU": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "GGU": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
_AMINO_ACID_NAMES = {
    "A": "alanine", "R": "arginine", "N": "asparagine", "D": "aspartic_acid",
    "C": "cysteine", "Q": "glutamine", "E": "glutamic_acid", "G": "glycine",
    "H": "histidine", "I": "isoleucine", "L": "leucine", "K": "lysine",
    "M": "methionine", "F": "phenylalanine", "P": "proline", "S": "serine",
    "T": "threonine", "W": "tryptophan", "Y": "tyrosine", "V": "valine",
    "*": "stop",
}

_UNIT_DEFS: dict[str, tuple[str, float, float]] = {
    "m": ("length", 1.0, 0.0), "meter": ("length", 1.0, 0.0), "meters": ("length", 1.0, 0.0),
    "cm": ("length", 0.01, 0.0), "mm": ("length", 0.001, 0.0), "km": ("length", 1000.0, 0.0),
    "in": ("length", 0.0254, 0.0), "inch": ("length", 0.0254, 0.0), "ft": ("length", 0.3048, 0.0),
    "yd": ("length", 0.9144, 0.0), "mi": ("length", 1609.344, 0.0),
    "kg": ("mass", 1.0, 0.0), "g": ("mass", 0.001, 0.0), "mg": ("mass", 0.000001, 0.0),
    "lb": ("mass", 0.45359237, 0.0), "oz": ("mass", 0.028349523125, 0.0),
    "s": ("time", 1.0, 0.0), "sec": ("time", 1.0, 0.0), "min": ("time", 60.0, 0.0), "h": ("time", 3600.0, 0.0), "hr": ("time", 3600.0, 0.0),
    "j": ("energy", 1.0, 0.0), "kj": ("energy", 1000.0, 0.0), "cal": ("energy", 4.184, 0.0), "kcal": ("energy", 4184.0, 0.0), "ev": ("energy", 1.602176634e-19, 0.0),
    "pa": ("pressure", 1.0, 0.0), "kpa": ("pressure", 1000.0, 0.0), "atm": ("pressure", 101325.0, 0.0), "mmhg": ("pressure", 133.322368, 0.0),
    "c": ("temperature", 1.0, 273.15), "celsius": ("temperature", 1.0, 273.15),
    "k": ("temperature", 1.0, 0.0), "kelvin": ("temperature", 1.0, 0.0),
    "f": ("temperature", 5.0 / 9.0, 255.3722222222222), "fahrenheit": ("temperature", 5.0 / 9.0, 255.3722222222222),
}


@dataclass(slots=True)
class ToolExecutionResult:
    tool_name: str
    normalized_args: dict[str, object]
    result_text: str
    success: bool
    error: str | None
    failure_class: str | None
    rewrite_hint: str | None
    from_cache: bool
    artifact_id: str


@dataclass(slots=True)
class ToolValidationResult:
    tool_name: str
    normalized_args: dict[str, object]
    valid: bool
    error: str | None = None
    failure_class: str | None = None
    rewrite_hint: str | None = None


class ToolFileCache:
    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self._lock = threading.RLock()

    def _cache_path(self, *, tool_name: str, normalized_args: dict[str, object], tool_version: str) -> Path:
        payload = {
            "tool_name": tool_name,
            "normalized_args": normalized_args,
            "tool_version": tool_version,
        }
        cache_key = sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return self.cache_dir / tool_name / f"{cache_key}.json"

    def load(self, *, tool_name: str, normalized_args: dict[str, object], tool_version: str) -> ToolExecutionResult | None:
        with self._lock:
            cache_path = self._cache_path(tool_name=tool_name, normalized_args=normalized_args, tool_version=tool_version)
            if not cache_path.exists():
                return None
            payload = json.loads(cache_path.read_text())
            return ToolExecutionResult(
                tool_name=tool_name,
                normalized_args=normalized_args,
                result_text=str(payload.get("result_text", "")),
                success=bool(payload.get("success", False)),
                error=str(payload.get("error")) if payload.get("error") is not None else None,
                failure_class=str(payload.get("failure_class")) if payload.get("failure_class") is not None else None,
                rewrite_hint=str(payload.get("rewrite_hint")) if payload.get("rewrite_hint") is not None else None,
                from_cache=True,
                artifact_id=str(payload.get("artifact_id", "")),
            )

    def store(
        self,
        *,
        tool_name: str,
        normalized_args: dict[str, object],
        tool_version: str,
        result: ToolExecutionResult,
    ) -> None:
        with self._lock:
            cache_path = self._cache_path(tool_name=tool_name, normalized_args=normalized_args, tool_version=tool_version)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(
                cache_path,
                {
                    "result_text": result.result_text,
                    "success": result.success,
                    "error": result.error,
                    "failure_class": result.failure_class,
                    "rewrite_hint": result.rewrite_hint,
                    "artifact_id": result.artifact_id,
                },
            )


class CalculatorLimitError(ValueError):
    """Raised when a calculator expression is syntactically valid but unsafe to expand."""


class SafeExpressionEvaluator:
    MAX_EXPONENT_ABS = 1000
    MAX_INT_DIGITS = 1000
    MAX_FLOAT_ABS = 1e100

    ALLOWED_BINOPS = {
        ast.Add: lambda a, b: a + b,
        ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b,
        ast.FloorDiv: lambda a, b: a // b,
        ast.Mod: lambda a, b: a % b,
        ast.Pow: lambda a, b: a**b,
    }
    ALLOWED_UNARYOPS = {
        ast.UAdd: lambda a: +a,
        ast.USub: lambda a: -a,
        ast.Not: lambda a: not a,
    }
    ALLOWED_CMPOPS = {
        ast.Eq: lambda a, b: a == b,
        ast.NotEq: lambda a, b: a != b,
        ast.Lt: lambda a, b: a < b,
        ast.LtE: lambda a, b: a <= b,
        ast.Gt: lambda a, b: a > b,
        ast.GtE: lambda a, b: a >= b,
    }
    ALLOWED_CALLS = {
        "abs": lambda a: abs(a),
    }

    def evaluate(self, expression: str) -> object:
        tree = ast.parse(expression, mode="eval")
        return self._check_value(self._eval(tree.body))

    def _eval(self, node: ast.AST) -> object:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, bool, str)):
                return self._check_value(node.value)
            raise ValueError("Unsupported constant type.")
        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type is ast.Pow:
                left = self._eval(node.left)
                right = self._eval(node.right)
                self._check_exponent(right)
                return self._check_value(left**right)
            if op_type not in self.ALLOWED_BINOPS:
                raise ValueError("Unsupported binary operator.")
            return self._check_value(self.ALLOWED_BINOPS[op_type](self._eval(node.left), self._eval(node.right)))
        if isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type not in self.ALLOWED_UNARYOPS:
                raise ValueError("Unsupported unary operator.")
            return self._check_value(self.ALLOWED_UNARYOPS[op_type](self._eval(node.operand)))
        if isinstance(node, ast.Compare):
            left = self._eval(node.left)
            for op, comparator in zip(node.ops, node.comparators, strict=True):
                op_type = type(op)
                if op_type not in self.ALLOWED_CMPOPS:
                    raise ValueError("Unsupported comparison operator.")
                right = self._eval(comparator)
                if not self.ALLOWED_CMPOPS[op_type](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.BoolOp):
            values = [bool(self._eval(value)) for value in node.values]
            if isinstance(node.op, ast.And):
                return all(values)
            if isinstance(node.op, ast.Or):
                return any(values)
            raise ValueError("Unsupported boolean operator.")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Unsupported function call.")
            func_name = node.func.id
            if func_name not in self.ALLOWED_CALLS:
                raise ValueError(f"Unsupported function: {func_name}.")
            if node.keywords:
                raise ValueError("Keyword arguments are not supported.")
            args = [self._eval(arg) for arg in node.args]
            return self._check_value(self.ALLOWED_CALLS[func_name](*args))
        if isinstance(node, ast.Name):
            raise ValueError("Unsupported identifier. Calculator only supports numeric expressions and abs().")
        raise ValueError("Unsupported expression.")

    def _check_exponent(self, value: object) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Power exponent must be numeric.")
        if isinstance(value, float) and not math.isfinite(value):
            raise CalculatorLimitError("Power exponent must be finite.")
        if abs(value) > self.MAX_EXPONENT_ABS:
            raise CalculatorLimitError(
                f"Power exponent is too large for calculator expansion; max absolute exponent is {self.MAX_EXPONENT_ABS}."
            )

    def _check_value(self, value: object) -> object:
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            if self._decimal_digit_count(value) > self.MAX_INT_DIGITS:
                raise CalculatorLimitError(
                    f"Calculator integer result is too large to return; max digits is {self.MAX_INT_DIGITS}."
                )
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise CalculatorLimitError("Calculator result must be finite.")
            if abs(value) > self.MAX_FLOAT_ABS:
                raise CalculatorLimitError(
                    f"Calculator floating-point result is too large; max absolute value is {self.MAX_FLOAT_ABS:g}."
                )
            return value
        return value

    def _decimal_digit_count(self, value: int) -> int:
        magnitude = abs(value)
        if magnitude == 0:
            return 1
        return int(magnitude.bit_length() * math.log10(2)) + 1


class ToolRegistry:
    TOOL_VERSION = "v6"

    def __init__(self, *, cache: ToolFileCache | None = None) -> None:
        self.cache = cache
        self._evaluator = SafeExpressionEvaluator()

    def available_tools(self) -> list[dict[str, object]]:
        return [
            {
                "tool_name": "calculator",
                "description": "Evaluate a deterministic numeric arithmetic/comparison expression exactly. Supports +, -, *, /, //, %, **, comparisons, booleans, and abs(). Use gcd, divides, mod_inverse, and parse_polynomial_coeffs instead of overloading calculator with those tasks.",
                "args_schema": {"expression": "string"},
            },
            {
                "tool_name": "gcd",
                "description": "Compute gcd(a, b) exactly for integer arguments.",
                "args_schema": {"a": "integer", "b": "integer"},
            },
            {
                "tool_name": "mod_inverse",
                "description": "Compute the modular inverse of a modulo modulus when it exists.",
                "args_schema": {"a": "integer", "modulus": "integer"},
            },
            {
                "tool_name": "divides",
                "description": "Check whether divisor divides dividend exactly.",
                "args_schema": {"divisor": "integer", "dividend": "integer"},
            },
            {
                "tool_name": "parse_polynomial_coeffs",
                "description": "Parse a univariate integer polynomial in x and return structured coefficients.",
                "args_schema": {"expression": "string", "variable": "string_optional"},
            },
            {
                "tool_name": "count_substring",
                "description": "Count exact substring occurrences in text.",
                "args_schema": {"text": "string", "substring": "string", "case_sensitive": "boolean_optional"},
            },
            {
                "tool_name": "regex_extract",
                "description": "Extract regex matches deterministically from text.",
                "args_schema": {
                    "text": "string",
                    "pattern": "string",
                    "group": "integer_optional",
                    "all_matches": "boolean_optional",
                },
            },
            {
                "tool_name": "json_query",
                "description": "Parse JSON text and read a dotted path like foo.bar.0.baz. Supports wildcard tokens * or [*].",
                "args_schema": {"json_text": "string", "path": "string"},
            },
            {
                "tool_name": "set_compare",
                "description": "Compare two string lists and return overlap and differences.",
                "args_schema": {"items_a": "array_of_strings", "items_b": "array_of_strings"},
            },
            {
                "tool_name": "periodic_table_lookup",
                "description": "Look up stable properties for common chemistry elements by symbol, name, or atomic number.",
                "args_schema": {"query": "string_or_integer"},
            },
            {
                "tool_name": "molecular_weight",
                "description": "Compute molar mass for a chemical formula using common element atomic masses. Supports parentheses and integer subscripts.",
                "args_schema": {"formula": "string"},
            },
            {
                "tool_name": "codon_translate",
                "description": "Translate a DNA or RNA nucleotide sequence into amino-acid one-letter codes and names using the standard genetic code.",
                "args_schema": {"sequence": "string", "stop_at_stop": "boolean_optional"},
            },
            {
                "tool_name": "mendelian_cross",
                "description": "Compute genotype and dominant/recessive phenotype ratios for a one-locus Mendelian cross such as Aa x Aa.",
                "args_schema": {"parent_a": "string", "parent_b": "string"},
            },
            {
                "tool_name": "truth_table",
                "description": "Build a truth table and classify a propositional-logic expression as tautology, contradiction, or contingent. Supports not, and, or, xor, ->, <->.",
                "args_schema": {"expression": "string"},
            },
            {
                "tool_name": "unit_convert",
                "description": "Convert common physics/chemistry units for length, mass, time, energy, pressure, and temperature.",
                "args_schema": {"value": "number", "from_unit": "string", "to_unit": "string"},
            },
            {
                "tool_name": "statistics_summary",
                "description": "Compute n, mean, median, min/max, population/sample variance, and standard deviation for numeric data.",
                "args_schema": {"values": "array_of_numbers"},
            },
        ]

    def execute(self, *, tool_name: str, tool_args: dict[str, object]) -> ToolExecutionResult:
        validation = self.validate_call(tool_name=tool_name, tool_args=tool_args)
        normalized_args = validation.normalized_args
        artifact_id = self.artifact_id_for(tool_name=tool_name, normalized_args=normalized_args)

        if self.cache is not None:
            cached = self.cache.load(tool_name=tool_name, normalized_args=normalized_args, tool_version=self.TOOL_VERSION)
            if cached is not None:
                return cached

        if not validation.valid:
            result = ToolExecutionResult(
                tool_name=tool_name,
                normalized_args=normalized_args,
                result_text="",
                success=False,
                error=validation.error,
                failure_class=validation.failure_class,
                rewrite_hint=validation.rewrite_hint,
                from_cache=False,
                artifact_id=artifact_id,
            )
            if self.cache is not None:
                self.cache.store(tool_name=tool_name, normalized_args=normalized_args, tool_version=self.TOOL_VERSION, result=result)
            return result

        result = self._execute_uncached(tool_name=tool_name, normalized_args=normalized_args, artifact_id=artifact_id)
        if self.cache is not None:
            self.cache.store(tool_name=tool_name, normalized_args=normalized_args, tool_version=self.TOOL_VERSION, result=result)
        return result

    def artifact_id_for(self, *, tool_name: str, normalized_args: dict[str, object]) -> str:
        return self._artifact_id(tool_name=tool_name, normalized_args=normalized_args)

    def validate_call(self, *, tool_name: str, tool_args: dict[str, object]) -> ToolValidationResult:
        normalized_args = self._normalize_args(tool_name=tool_name, tool_args=tool_args)
        if tool_name == "calculator":
            return self._validate_calculator_call(normalized_args=normalized_args)
        if tool_name == "gcd":
            return self._validate_integer_pair_call(tool_name=tool_name, normalized_args=normalized_args, first_key="a", second_key="b")
        if tool_name == "mod_inverse":
            result = self._validate_integer_pair_call(
                tool_name=tool_name,
                normalized_args=normalized_args,
                first_key="a",
                second_key="modulus",
            )
            if not result.valid:
                return result
            modulus = int(normalized_args["modulus"])
            if modulus == 0:
                return ToolValidationResult(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    valid=False,
                    error="mod_inverse requires a nonzero modulus.",
                    failure_class="invalid_tool_call",
                    rewrite_hint="Call mod_inverse only with integer args {a, modulus} and modulus != 0.",
                )
            return result
        if tool_name == "divides":
            return self._validate_integer_pair_call(
                tool_name=tool_name,
                normalized_args=normalized_args,
                first_key="divisor",
                second_key="dividend",
            )
        if tool_name == "parse_polynomial_coeffs":
            expression = str(normalized_args.get("expression", "")).strip()
            if not expression:
                return ToolValidationResult(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    valid=False,
                    error="Missing polynomial expression.",
                    failure_class="invalid_tool_call",
                    rewrite_hint="Call parse_polynomial_coeffs with a concrete univariate polynomial such as x^3 - 12*x + 5.",
                )
            variable = str(normalized_args.get("variable", "x")).strip() or "x"
            if not re.fullmatch(r"[A-Za-z]", variable):
                return ToolValidationResult(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    valid=False,
                    error="Polynomial variable must be a single ASCII letter.",
                    failure_class="invalid_tool_call",
                    rewrite_hint="Use parse_polynomial_coeffs with variable='x' unless you truly need another single-letter variable.",
                )
            try:
                self._parse_polynomial_coeffs(expression=expression, variable=variable)
            except ValueError as exc:
                return ToolValidationResult(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    valid=False,
                    error=str(exc),
                    failure_class="invalid_tool_call",
                    rewrite_hint="Use parse_polynomial_coeffs only for concrete univariate integer polynomials such as x^4 - 12*x + 9.",
                )
            return ToolValidationResult(tool_name=tool_name, normalized_args=normalized_args, valid=True)
        if tool_name == "json_query":
            path = str(normalized_args.get("path", "")).strip()
            if path:
                try:
                    self._validate_json_path(path)
                except ValueError as exc:
                    return ToolValidationResult(
                        tool_name=tool_name,
                        normalized_args=normalized_args,
                        valid=False,
                        error=str(exc),
                        failure_class="invalid_tool_call",
                        rewrite_hint="Use dotted paths like foo.bar.0.baz or wildcards * / [*].",
                    )
            return ToolValidationResult(tool_name=tool_name, normalized_args=normalized_args, valid=True)
        if tool_name == "count_substring":
            text = str(normalized_args.get("text", ""))
            substring = str(normalized_args.get("substring", ""))
            if not text or not substring:
                return ToolValidationResult(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    valid=False,
                    error="count_substring requires non-empty text and substring.",
                    failure_class="invalid_tool_call",
                    rewrite_hint="Provide both the full text and a concrete substring to count.",
                )
            return ToolValidationResult(tool_name=tool_name, normalized_args=normalized_args, valid=True)
        if tool_name == "regex_extract":
            pattern = str(normalized_args.get("pattern", "")).strip()
            text = str(normalized_args.get("text", ""))
            if not pattern or not text:
                return ToolValidationResult(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    valid=False,
                    error="regex_extract requires non-empty text and pattern.",
                    failure_class="invalid_tool_call",
                    rewrite_hint="Provide both the source text and a valid regex pattern.",
                )
            try:
                re.compile(pattern)
            except re.error as exc:
                return ToolValidationResult(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    valid=False,
                    error=f"Invalid regex pattern: {exc}",
                    failure_class="invalid_tool_call",
                    rewrite_hint="Fix the regex syntax before retrying regex_extract.",
                )
            return ToolValidationResult(tool_name=tool_name, normalized_args=normalized_args, valid=True)
        if tool_name == "set_compare":
            items_a = normalized_args.get("items_a", [])
            items_b = normalized_args.get("items_b", [])
            if not isinstance(items_a, list) or not isinstance(items_b, list):
                return ToolValidationResult(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    valid=False,
                    error="set_compare requires two string lists.",
                    failure_class="invalid_tool_call",
                    rewrite_hint="Pass arrays of strings as items_a and items_b.",
                )
            return ToolValidationResult(tool_name=tool_name, normalized_args=normalized_args, valid=True)
        if tool_name == "periodic_table_lookup":
            query = str(normalized_args.get("query", "")).strip()
            if not query:
                return ToolValidationResult(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    valid=False,
                    error="periodic_table_lookup requires a symbol, element name, or atomic number.",
                    failure_class="invalid_tool_call",
                    rewrite_hint="Call periodic_table_lookup with query='C', query='carbon', or query=6.",
                )
            if self._lookup_element(query) is None:
                return ToolValidationResult(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    valid=False,
                    error=f"Unsupported or unknown element: {query}",
                    failure_class="invalid_tool_call",
                    rewrite_hint="Use common element symbols/names supported by the tool, or use retrieval for rarer periodic-table facts.",
                )
            return ToolValidationResult(tool_name=tool_name, normalized_args=normalized_args, valid=True)
        if tool_name == "molecular_weight":
            formula = str(normalized_args.get("formula", "")).strip()
            if not formula:
                return ToolValidationResult(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    valid=False,
                    error="molecular_weight requires a chemical formula.",
                    failure_class="invalid_tool_call",
                    rewrite_hint="Call molecular_weight with a formula such as H2O, CO2, Ca(OH)2, or C6H12O6.",
                )
            try:
                self._parse_formula_counts(formula)
            except ValueError as exc:
                return ToolValidationResult(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    valid=False,
                    error=str(exc),
                    failure_class="invalid_tool_call",
                    rewrite_hint="Use a concrete formula with supported common element symbols and integer subscripts.",
                )
            return ToolValidationResult(tool_name=tool_name, normalized_args=normalized_args, valid=True)
        if tool_name == "codon_translate":
            sequence = str(normalized_args.get("sequence", "")).strip()
            if not sequence:
                return ToolValidationResult(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    valid=False,
                    error="codon_translate requires a DNA or RNA sequence.",
                    failure_class="invalid_tool_call",
                    rewrite_hint="Call codon_translate with a nucleotide sequence such as ATGGAA or AUGGAA.",
                )
            if re.search(r"[^ACGU]", sequence):
                return ToolValidationResult(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    valid=False,
                    error="Sequence contains characters outside A/C/G/T/U.",
                    failure_class="invalid_tool_call",
                    rewrite_hint="Use only DNA/RNA bases A, C, G, T, and U.",
                )
            return ToolValidationResult(tool_name=tool_name, normalized_args=normalized_args, valid=True)
        if tool_name == "mendelian_cross":
            try:
                self._mendelian_cross(
                    str(normalized_args.get("parent_a", "")),
                    str(normalized_args.get("parent_b", "")),
                )
            except ValueError as exc:
                return ToolValidationResult(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    valid=False,
                    error=str(exc),
                    failure_class="invalid_tool_call",
                    rewrite_hint="Use one-locus genotypes with two alleles each, such as Aa x Aa or TT x tt.",
                )
            return ToolValidationResult(tool_name=tool_name, normalized_args=normalized_args, valid=True)
        if tool_name == "truth_table":
            expression = str(normalized_args.get("expression", "")).strip()
            if not expression:
                return ToolValidationResult(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    valid=False,
                    error="truth_table requires a propositional-logic expression.",
                    failure_class="invalid_tool_call",
                    rewrite_hint="Use expressions such as 'P -> Q', '(P and Q) -> P', or 'P xor Q'.",
                )
            try:
                self._truth_table(expression)
            except ValueError as exc:
                return ToolValidationResult(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    valid=False,
                    error=str(exc),
                    failure_class="invalid_tool_call",
                    rewrite_hint="Use variables plus not/and/or/xor/->/<-> and parentheses.",
                )
            return ToolValidationResult(tool_name=tool_name, normalized_args=normalized_args, valid=True)
        if tool_name == "unit_convert":
            try:
                self._convert_unit(
                    float(normalized_args.get("value", 0.0)),
                    str(normalized_args.get("from_unit", "")),
                    str(normalized_args.get("to_unit", "")),
                )
            except (TypeError, ValueError) as exc:
                return ToolValidationResult(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    valid=False,
                    error=str(exc),
                    failure_class="invalid_tool_call",
                    rewrite_hint="Use compatible common units, e.g. value=25 from_unit='C' to_unit='F' or value=1 from_unit='atm' to_unit='kPa'.",
                )
            return ToolValidationResult(tool_name=tool_name, normalized_args=normalized_args, valid=True)
        if tool_name == "statistics_summary":
            values = normalized_args.get("values", [])
            if not isinstance(values, list) or not values:
                return ToolValidationResult(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    valid=False,
                    error="statistics_summary requires a non-empty numeric list.",
                    failure_class="invalid_tool_call",
                    rewrite_hint="Pass numbers as values=[...].",
                )
            return ToolValidationResult(tool_name=tool_name, normalized_args=normalized_args, valid=True)
        known_tool_names = {item["tool_name"] for item in self.available_tools()}
        if tool_name not in known_tool_names:
            return ToolValidationResult(
                tool_name=tool_name,
                normalized_args=normalized_args,
                valid=False,
                error=f"Unknown tool: {tool_name}",
                failure_class="invalid_tool_call",
                rewrite_hint="Choose one of the listed deterministic tools instead of inventing a new tool name.",
            )
        return ToolValidationResult(tool_name=tool_name, normalized_args=normalized_args, valid=True)

    def _normalize_args(self, *, tool_name: str, tool_args: dict[str, object]) -> dict[str, object]:
        if not isinstance(tool_args, dict):
            return {}
        if tool_name == "calculator":
            expression = self._normalize_calculator_expression(str(tool_args.get("expression", "")).strip())
            return {"expression": expression}
        if tool_name == "gcd":
            return {
                "a": self._normalize_integer_arg(tool_args.get("a")),
                "b": self._normalize_integer_arg(tool_args.get("b")),
            }
        if tool_name == "mod_inverse":
            return {
                "a": self._normalize_integer_arg(tool_args.get("a")),
                "modulus": self._normalize_integer_arg(tool_args.get("modulus", tool_args.get("m"))),
            }
        if tool_name == "divides":
            return {
                "divisor": self._normalize_integer_arg(tool_args.get("divisor", tool_args.get("p"))),
                "dividend": self._normalize_integer_arg(tool_args.get("dividend", tool_args.get("n"))),
            }
        if tool_name == "parse_polynomial_coeffs":
            return {
                "expression": str(tool_args.get("expression", "")).strip(),
                "variable": str(tool_args.get("variable", "x")).strip() or "x",
            }
        if tool_name == "count_substring":
            return {
                "text": str(tool_args.get("text", "")),
                "substring": str(tool_args.get("substring", "")),
                "case_sensitive": bool(tool_args.get("case_sensitive", True)),
            }
        if tool_name == "regex_extract":
            try:
                group = int(tool_args.get("group", 0))
            except (TypeError, ValueError):
                group = 0
            return {
                "text": str(tool_args.get("text", "")),
                "pattern": str(tool_args.get("pattern", "")),
                "group": group,
                "all_matches": bool(tool_args.get("all_matches", False)),
            }
        if tool_name == "json_query":
            return {
                "json_text": str(tool_args.get("json_text", "")),
                "path": str(tool_args.get("path", "")).strip(),
            }
        if tool_name == "set_compare":
            return {
                "items_a": [str(item) for item in self._coerce_list(tool_args.get("items_a"))],
                "items_b": [str(item) for item in self._coerce_list(tool_args.get("items_b"))],
            }
        if tool_name == "periodic_table_lookup":
            return {"query": str(tool_args.get("query", tool_args.get("element", ""))).strip()}
        if tool_name == "molecular_weight":
            return {"formula": str(tool_args.get("formula", "")).strip()}
        if tool_name == "codon_translate":
            sequence = str(tool_args.get("sequence", "")).strip().upper().replace(" ", "").replace("\n", "")
            sequence = sequence.replace("T", "U")
            return {"sequence": sequence, "stop_at_stop": bool(tool_args.get("stop_at_stop", False))}
        if tool_name == "mendelian_cross":
            return {
                "parent_a": str(tool_args.get("parent_a", tool_args.get("a", ""))).strip(),
                "parent_b": str(tool_args.get("parent_b", tool_args.get("b", ""))).strip(),
            }
        if tool_name == "truth_table":
            return {"expression": str(tool_args.get("expression", "")).strip()}
        if tool_name == "unit_convert":
            return {
                "value": self._normalize_float_arg(tool_args.get("value")),
                "from_unit": str(tool_args.get("from_unit", tool_args.get("from", ""))).strip(),
                "to_unit": str(tool_args.get("to_unit", tool_args.get("to", ""))).strip(),
            }
        if tool_name == "statistics_summary":
            return {"values": self._coerce_number_list(tool_args.get("values", tool_args.get("data", [])))}
        return dict(tool_args)

    def _coerce_list(self, value: object) -> list[object]:
        if isinstance(value, list):
            return list(value)
        return []

    def _normalize_integer_arg(self, value: object) -> object:
        if value is None:
            return ""
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        text = str(value).strip()
        if not text:
            return ""
        try:
            return int(text)
        except ValueError:
            return text

    def _normalize_float_arg(self, value: object) -> object:
        if value is None:
            return ""
        if isinstance(value, bool):
            return float(int(value))
        if isinstance(value, (int, float)):
            return float(value)
        text = str(value).strip()
        if not text:
            return ""
        try:
            return float(text)
        except ValueError:
            return text

    def _coerce_number_list(self, value: object) -> list[float]:
        items = value if isinstance(value, list) else []
        numbers: list[float] = []
        for item in items:
            try:
                numbers.append(float(item))
            except (TypeError, ValueError):
                continue
        return numbers

    def _validate_integer_pair_call(
        self,
        *,
        tool_name: str,
        normalized_args: dict[str, object],
        first_key: str,
        second_key: str,
    ) -> ToolValidationResult:
        left = normalized_args.get(first_key)
        right = normalized_args.get(second_key)
        if not isinstance(left, int) or not isinstance(right, int):
            return ToolValidationResult(
                tool_name=tool_name,
                normalized_args=normalized_args,
                valid=False,
                error=f"{tool_name} requires integer args '{first_key}' and '{second_key}'.",
                failure_class="invalid_tool_call",
                rewrite_hint=f"Call {tool_name} with concrete integer args {{{first_key}, {second_key}}}.",
            )
        return ToolValidationResult(tool_name=tool_name, normalized_args=normalized_args, valid=True)

    def _validate_calculator_call(self, *, normalized_args: dict[str, object]) -> ToolValidationResult:
        expression = str(normalized_args.get("expression", "")).strip()
        if not expression:
            return ToolValidationResult(
                tool_name="calculator",
                normalized_args=normalized_args,
                valid=False,
                error="Missing expression.",
                failure_class="invalid_tool_call",
                rewrite_hint="Call calculator only with a concrete numeric expression such as (-12) % 9 or abs(-12) % 3 == 0.",
            )

        normalized_expression = expression.casefold()
        if re.search(r"\bgcd\s*\(", normalized_expression):
            return ToolValidationResult(
                tool_name="calculator",
                normalized_args=normalized_args,
                valid=False,
                error="calculator does not support gcd(...). Use tool gcd with integer args {a, b}.",
                failure_class="invalid_tool_call",
                rewrite_hint="Rewrite this as tool_name='gcd' with tool_args={'a': ..., 'b': ...}.",
            )
        if re.search(r"\bmod_inverse\s*\(", normalized_expression):
            return ToolValidationResult(
                tool_name="calculator",
                normalized_args=normalized_args,
                valid=False,
                error="calculator does not support mod_inverse(...). Use tool mod_inverse with integer args {a, modulus}.",
                failure_class="invalid_tool_call",
                rewrite_hint="Rewrite this as tool_name='mod_inverse' with tool_args={'a': ..., 'modulus': ...}.",
            )
        if re.search(r"\bpow\s*\(", normalized_expression):
            return ToolValidationResult(
                tool_name="calculator",
                normalized_args=normalized_args,
                valid=False,
                error="calculator does not support pow(...). Use ** for powers, or use another deterministic tool.",
                failure_class="invalid_tool_call",
                rewrite_hint="Rewrite powers as **, for example 5**2 instead of pow(5, 2).",
            )
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            return ToolValidationResult(
                tool_name="calculator",
                normalized_args=normalized_args,
                valid=False,
                error=f"Invalid calculator expression: {exc.msg}",
                failure_class="invalid_tool_call",
                rewrite_hint="Rewrite the expression using only numbers, arithmetic operators, comparisons, booleans, and abs().",
            )
        try:
            self._lint_calculator_ast(tree.body)
        except Exception as exc:
            return ToolValidationResult(
                tool_name="calculator",
                normalized_args=normalized_args,
                valid=False,
                error=str(exc),
                failure_class="invalid_tool_call",
                rewrite_hint="Use only concrete numeric expressions in calculator. For gcd/divisibility/modular inverse/polynomials, switch to the corresponding micro-tool.",
            )
        try:
            self._evaluator.evaluate(expression)
        except CalculatorLimitError as exc:
            return ToolValidationResult(
                tool_name="calculator",
                normalized_args=normalized_args,
                valid=False,
                error=str(exc),
                failure_class="invalid_tool_call",
                rewrite_hint=(
                    "Do not expand giant powers in calculator. Reduce the expression first, "
                    "or use Python with modular arithmetic such as pow(base, exponent, modulus)."
                ),
            )
        except Exception:
            pass
        return ToolValidationResult(tool_name="calculator", normalized_args=normalized_args, valid=True)

    def _validate_json_path(self, path: str) -> None:
        for part in path.split("."):
            token = part.strip()
            if not token:
                continue
            if token in {"*", "[*]"}:
                continue
            if token.startswith("[") and token.endswith("]"):
                inner = token[1:-1].strip()
                if inner.isdigit():
                    continue
                raise ValueError(f"Invalid bracketed json_query token: {token}")
            if token.isdigit():
                continue
            if re.fullmatch(r"[A-Za-z0-9_\-]+", token):
                continue
            raise ValueError(f"Invalid json_query token: {token}")

    def _lint_calculator_ast(self, node: ast.AST) -> None:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, bool)):
                return
            raise ValueError("Calculator only supports numeric and boolean constants.")
        if isinstance(node, ast.BinOp):
            if type(node.op) not in SafeExpressionEvaluator.ALLOWED_BINOPS:
                raise ValueError("Unsupported binary operator in calculator expression.")
            self._lint_calculator_ast(node.left)
            self._lint_calculator_ast(node.right)
            return
        if isinstance(node, ast.UnaryOp):
            if type(node.op) not in SafeExpressionEvaluator.ALLOWED_UNARYOPS:
                raise ValueError("Unsupported unary operator in calculator expression.")
            self._lint_calculator_ast(node.operand)
            return
        if isinstance(node, ast.Compare):
            self._lint_calculator_ast(node.left)
            for op, comparator in zip(node.ops, node.comparators, strict=True):
                if type(op) not in SafeExpressionEvaluator.ALLOWED_CMPOPS:
                    raise ValueError("Unsupported comparison operator in calculator expression.")
                self._lint_calculator_ast(comparator)
            return
        if isinstance(node, ast.BoolOp):
            if not isinstance(node.op, (ast.And, ast.Or)):
                raise ValueError("Unsupported boolean operator in calculator expression.")
            for value in node.values:
                self._lint_calculator_ast(value)
            return
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Unsupported function call in calculator expression.")
            if node.func.id not in SafeExpressionEvaluator.ALLOWED_CALLS:
                raise ValueError(f"Unsupported function: {node.func.id}.")
            if node.keywords:
                raise ValueError("Keyword arguments are not supported in calculator expressions.")
            for arg in node.args:
                self._lint_calculator_ast(arg)
            return
        if isinstance(node, ast.Name):
            raise ValueError("Unsupported identifier. Calculator only supports concrete numeric expressions and abs().")
        raise ValueError("Unsupported calculator expression.")

    def _normalize_calculator_expression(self, expression: str) -> str:
        if not expression:
            return ""
        normalized = expression.replace("^", "**")
        divides_match = re.match(
            r"^\s*([-+]?\d+(?:\.\d+)?)\s+divides\s+([-+]?\d+(?:\.\d+)?)(?:\b.*)?$",
            normalized,
            flags=re.IGNORECASE,
        )
        if divides_match:
            divisor = divides_match.group(1)
            dividend = divides_match.group(2)
            return f"({dividend}) % ({divisor}) == 0"
        return normalized

    def _artifact_id(self, *, tool_name: str, normalized_args: dict[str, object]) -> str:
        key = sha256(json.dumps({"tool_name": tool_name, "normalized_args": normalized_args}, sort_keys=True).encode("utf-8")).hexdigest()
        return f"tool::{tool_name}::{key[:12]}"

    def _parse_polynomial_coeffs(self, *, expression: str, variable: str) -> dict[str, object]:
        normalized = expression.replace(" ", "")
        if not normalized:
            raise ValueError("Missing polynomial expression.")
        if normalized[0] not in "+-":
            normalized = f"+{normalized}"
        terms = re.findall(r"[+-][^+-]+", normalized)
        if not terms:
            raise ValueError("Could not parse polynomial terms.")

        coeffs: dict[int, int] = {}
        variable_pattern = re.escape(variable)
        term_re = re.compile(rf"(?:(\d+)\*?)?{variable_pattern}(?:\^(\d+))?$")
        for term in terms:
            sign = -1 if term[0] == "-" else 1
            body = term[1:]
            if not body:
                raise ValueError("Malformed polynomial term.")
            if variable not in body:
                if not re.fullmatch(r"\d+", body):
                    raise ValueError(f"Unsupported polynomial term: {term}")
                degree = 0
                coefficient = sign * int(body)
            else:
                body_no_stars = body.replace("*", "")
                match = term_re.fullmatch(body_no_stars)
                if match is None:
                    raise ValueError(f"Unsupported polynomial term: {term}")
                raw_coeff = match.group(1)
                raw_degree = match.group(2)
                coefficient = sign * (int(raw_coeff) if raw_coeff else 1)
                degree = int(raw_degree) if raw_degree is not None else 1
            coeffs[degree] = coeffs.get(degree, 0) + coefficient

        if not coeffs:
            raise ValueError("Polynomial has no coefficients.")
        max_degree = max(coeffs)
        coefficients_by_degree = {str(degree): coeffs.get(degree, 0) for degree in range(0, max_degree + 1)}
        coefficients_desc = [coefficients_by_degree[str(degree)] for degree in range(max_degree, -1, -1)]
        nonzero_terms = [
            {"degree": degree, "coefficient": coefficient}
            for degree, coefficient in sorted(coeffs.items(), reverse=True)
            if coefficient != 0
        ]
        return {
            "variable": variable,
            "degree": max_degree,
            "coefficients_by_degree": coefficients_by_degree,
            "coefficients_desc": coefficients_desc,
            "nonzero_terms": nonzero_terms,
        }

    def _json_query(self, *, json_text: str, path: str) -> object:
        value = json.loads(json_text)
        return self._resolve_json_path(value, path)

    def _resolve_json_path(self, value: object, path: str) -> object:
        if not path:
            return value
        tokens = [self._normalize_json_path_token(part) for part in path.split(".") if part.strip()]
        return self._resolve_json_tokens(value, tokens)

    def _normalize_json_path_token(self, token: str) -> str:
        cleaned = token.strip()
        if cleaned == "[*]":
            return "*"
        if cleaned.startswith("[") and cleaned.endswith("]") and cleaned[1:-1].strip().isdigit():
            return cleaned[1:-1].strip()
        return cleaned

    def _resolve_json_tokens(self, current: object, tokens: list[str]) -> object:
        if not tokens:
            return current
        token = tokens[0]
        rest = tokens[1:]
        if token == "*":
            if isinstance(current, list):
                return [self._resolve_json_tokens(item, rest) for item in current]
            if isinstance(current, dict):
                return [self._resolve_json_tokens(item, rest) for item in current.values()]
            raise TypeError(f"Cannot apply wildcard to object of type {type(current).__name__}")
        if isinstance(current, list):
            try:
                index = int(token)
            except ValueError as exc:
                raise ValueError(f"Invalid list index: {token}") from exc
            return self._resolve_json_tokens(current[index], rest)
        if isinstance(current, dict):
            if token not in current:
                raise KeyError(f"Missing key: {token}")
            return self._resolve_json_tokens(current[token], rest)
        raise TypeError(f"Cannot descend into object of type {type(current).__name__}")

    def _stringify_value(self, value: object) -> str:
        if isinstance(value, (dict, list, tuple, bool, int, float)) or value is None:
            return json.dumps(value, ensure_ascii=True, sort_keys=True)
        return str(value)

    def _lookup_element(self, query: str) -> dict[str, object] | None:
        cleaned = query.strip()
        if cleaned.isdigit():
            return _ELEMENTS_BY_NUMBER.get(int(cleaned))
        symbol = cleaned[:1].upper() + cleaned[1:].lower()
        if symbol in _ELEMENTS:
            return _ELEMENTS[symbol]
        return _ELEMENTS_BY_NAME.get(cleaned.casefold())

    def _parse_formula_counts(self, formula: str) -> dict[str, int]:
        text = formula.strip()
        if not text:
            raise ValueError("Missing chemical formula.")
        pos = 0

        def parse_group(stop_at_paren: bool = False) -> dict[str, int]:
            nonlocal pos
            counts: dict[str, int] = {}
            while pos < len(text):
                char = text[pos]
                if char == ")":
                    if not stop_at_paren:
                        raise ValueError("Unmatched ')' in formula.")
                    pos += 1
                    return counts
                if char == "(":
                    pos += 1
                    nested = parse_group(stop_at_paren=True)
                    multiplier = parse_number()
                    for symbol, count in nested.items():
                        counts[symbol] = counts.get(symbol, 0) + count * multiplier
                    continue
                if not char.isupper():
                    raise ValueError(f"Expected element symbol at position {pos + 1}.")
                symbol = char
                pos += 1
                if pos < len(text) and text[pos].islower():
                    symbol += text[pos]
                    pos += 1
                if symbol not in _ATOMIC_MASSES:
                    raise ValueError(f"Unsupported element symbol: {symbol}")
                count = parse_number()
                counts[symbol] = counts.get(symbol, 0) + count
            if stop_at_paren:
                raise ValueError("Unmatched '(' in formula.")
            return counts

        def parse_number() -> int:
            nonlocal pos
            start = pos
            while pos < len(text) and text[pos].isdigit():
                pos += 1
            if start == pos:
                return 1
            value = int(text[start:pos])
            if value <= 0:
                raise ValueError("Formula subscripts must be positive integers.")
            return value

        counts = parse_group()
        if pos != len(text):
            raise ValueError("Could not parse full formula.")
        return counts

    def _molecular_weight(self, formula: str) -> dict[str, object]:
        counts = self._parse_formula_counts(formula)
        contributions = {
            symbol: round(_ATOMIC_MASSES[symbol] * count, 6)
            for symbol, count in sorted(counts.items())
        }
        total = sum(contributions.values())
        return {
            "formula": formula,
            "atom_counts": dict(sorted(counts.items())),
            "mass_contributions": contributions,
            "molar_mass_g_per_mol": round(total, 6),
        }

    def _translate_codons(self, sequence: str, *, stop_at_stop: bool) -> dict[str, object]:
        amino_acids: list[str] = []
        codons: list[dict[str, object]] = []
        for index in range(0, len(sequence) - len(sequence) % 3, 3):
            codon = sequence[index : index + 3]
            aa = _CODON_TABLE[codon]
            codons.append({"position": index // 3 + 1, "codon": codon, "amino_acid": aa, "name": _AMINO_ACID_NAMES[aa]})
            if aa == "*" and stop_at_stop:
                break
            amino_acids.append(aa)
        partial = sequence[len(sequence) - len(sequence) % 3 :] if len(sequence) % 3 else ""
        return {
            "rna_sequence": sequence,
            "amino_acids": "".join(amino_acids),
            "amino_acid_names": [_AMINO_ACID_NAMES[aa] for aa in amino_acids],
            "codons": codons,
            "partial_codon": partial or None,
        }

    def _mendelian_cross(self, parent_a: str, parent_b: str) -> dict[str, object]:
        a = parent_a.strip()
        b = parent_b.strip()
        if len(a) != 2 or len(b) != 2 or not a.isalpha() or not b.isalpha():
            raise ValueError("mendelian_cross supports one-locus two-allele genotypes only.")
        locus = a[0].casefold()
        if any(ch.casefold() != locus for ch in a + b):
            raise ValueError("Both parents must use the same one-locus allele letter.")

        counts: dict[str, int] = {}
        phenotype_counts = {"dominant": 0, "recessive": 0}
        for left in a:
            for right in b:
                genotype = "".join(sorted([left, right], key=lambda ch: (ch.islower(), ch)))
                counts[genotype] = counts.get(genotype, 0) + 1
                phenotype_counts["dominant" if any(ch.isupper() for ch in genotype) else "recessive"] += 1
        total = sum(counts.values())
        return {
            "parent_a": a,
            "parent_b": b,
            "genotype_counts": dict(sorted(counts.items())),
            "genotype_ratios": {key: f"{value}/{total}" for key, value in sorted(counts.items())},
            "phenotype_counts": phenotype_counts,
            "phenotype_ratios": {key: f"{value}/{total}" for key, value in phenotype_counts.items()},
        }

    def _truth_table(self, expression: str) -> dict[str, object]:
        tokens = self._logic_tokens(expression)
        variables = sorted({token for token in tokens if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", token) and token.lower() not in {"not", "and", "or", "xor"}})
        if not variables:
            raise ValueError("Expression must contain at least one propositional variable.")
        if len(variables) > 6:
            raise ValueError("truth_table supports at most 6 variables.")

        rows = []
        results = []
        for mask in range(2 ** len(variables)):
            env = {var: bool(mask & (1 << (len(variables) - idx - 1))) for idx, var in enumerate(variables)}
            value = self._eval_logic_expression(tokens, env)
            rows.append({"assignment": env, "value": value})
            results.append(value)
        classification = "tautology" if all(results) else "contradiction" if not any(results) else "contingent"
        return {"expression": expression, "variables": variables, "rows": rows, "classification": classification}

    def _logic_tokens(self, expression: str) -> list[str]:
        text = expression.replace("<=>", "<->").replace("=>", "->")
        pattern = r"<->|->|[()]|[!~¬&∧|∨]|[A-Za-z][A-Za-z0-9_]*"
        tokens = re.findall(pattern, text)
        if not tokens:
            raise ValueError("Could not tokenize logic expression.")
        compact = re.sub(r"\s+", "", text)
        token_compact = "".join(tokens).replace("¬", "not").replace("∧", "and").replace("∨", "or")
        if not compact:
            raise ValueError("Empty logic expression.")
        if len(token_compact) < len(compact.replace("¬", "not").replace("∧", "and").replace("∨", "or")):
            raise ValueError("Unsupported token in logic expression.")
        return tokens

    def _eval_logic_expression(self, tokens: list[str], env: dict[str, bool]) -> bool:
        pos = 0

        def peek() -> str | None:
            return tokens[pos] if pos < len(tokens) else None

        def consume(expected: str | None = None) -> str:
            nonlocal pos
            if pos >= len(tokens):
                raise ValueError("Unexpected end of logic expression.")
            token = tokens[pos]
            if expected is not None and token != expected:
                raise ValueError(f"Expected {expected}, got {token}.")
            pos += 1
            return token

        def parse_iff() -> bool:
            value = parse_implies()
            while peek() == "<->":
                consume("<->")
                rhs = parse_implies()
                value = value == rhs
            return value

        def parse_implies() -> bool:
            value = parse_or()
            if peek() == "->":
                consume("->")
                rhs = parse_implies()
                value = (not value) or rhs
            return value

        def parse_or() -> bool:
            value = parse_xor()
            while (peek() or "").lower() in {"or", "|", "∨"}:
                consume()
                rhs = parse_xor()
                value = value or rhs
            return value

        def parse_xor() -> bool:
            value = parse_and()
            while (peek() or "").lower() == "xor":
                consume()
                value = value ^ parse_and()
            return value

        def parse_and() -> bool:
            value = parse_not()
            while (peek() or "").lower() in {"and", "&", "∧"}:
                consume()
                rhs = parse_not()
                value = value and rhs
            return value

        def parse_not() -> bool:
            token = peek()
            if token is not None and token.lower() in {"not", "!", "~", "¬"}:
                consume()
                return not parse_not()
            return parse_atom()

        def parse_atom() -> bool:
            token = peek()
            if token == "(":
                consume("(")
                value = parse_iff()
                consume(")")
                return value
            token = consume()
            if token not in env:
                raise ValueError(f"Unknown logic variable or operator: {token}")
            return env[token]

        result = parse_iff()
        if pos != len(tokens):
            raise ValueError(f"Unexpected token: {tokens[pos]}")
        return bool(result)

    def _convert_unit(self, value: float, from_unit: str, to_unit: str) -> dict[str, object]:
        source = from_unit.strip().casefold()
        target = to_unit.strip().casefold()
        if source not in _UNIT_DEFS:
            raise ValueError(f"Unsupported from_unit: {from_unit}")
        if target not in _UNIT_DEFS:
            raise ValueError(f"Unsupported to_unit: {to_unit}")
        source_dim, source_scale, source_offset = _UNIT_DEFS[source]
        target_dim, target_scale, target_offset = _UNIT_DEFS[target]
        if source_dim != target_dim:
            raise ValueError(f"Incompatible units: {from_unit} is {source_dim}, {to_unit} is {target_dim}.")
        base_value = value * source_scale + source_offset
        converted = (base_value - target_offset) / target_scale
        return {
            "value": value,
            "from_unit": from_unit,
            "to_unit": to_unit,
            "dimension": source_dim,
            "converted_value": converted,
        }

    def _statistics_summary(self, values: list[float]) -> dict[str, object]:
        xs = sorted(float(x) for x in values)
        n = len(xs)
        mean = sum(xs) / n
        if n % 2:
            median = xs[n // 2]
        else:
            median = (xs[n // 2 - 1] + xs[n // 2]) / 2.0
        pop_var = sum((x - mean) ** 2 for x in xs) / n
        sample_var = sum((x - mean) ** 2 for x in xs) / (n - 1) if n > 1 else None
        return {
            "n": n,
            "mean": mean,
            "median": median,
            "min": xs[0],
            "max": xs[-1],
            "population_variance": pop_var,
            "population_sd": math.sqrt(pop_var),
            "sample_variance": sample_var,
            "sample_sd": math.sqrt(sample_var) if sample_var is not None else None,
        }

    def _execute_uncached(self, *, tool_name: str, normalized_args: dict[str, object], artifact_id: str) -> ToolExecutionResult:
        try:
            if tool_name == "calculator":
                value = self._evaluator.evaluate(str(normalized_args["expression"]))
                return self._success_result(tool_name=tool_name, normalized_args=normalized_args, result_text=str(value), artifact_id=artifact_id)
            if tool_name == "gcd":
                result = math.gcd(int(normalized_args["a"]), int(normalized_args["b"]))
                return self._success_result(tool_name=tool_name, normalized_args=normalized_args, result_text=str(result), artifact_id=artifact_id)
            if tool_name == "mod_inverse":
                a = int(normalized_args["a"])
                modulus = int(normalized_args["modulus"])
                inverse = pow(a, -1, modulus)
                return self._success_result(tool_name=tool_name, normalized_args=normalized_args, result_text=str(inverse), artifact_id=artifact_id)
            if tool_name == "divides":
                divisor = int(normalized_args["divisor"])
                dividend = int(normalized_args["dividend"])
                if divisor == 0:
                    raise ValueError("divides requires a nonzero divisor.")
                result = dividend % divisor == 0
                return self._success_result(tool_name=tool_name, normalized_args=normalized_args, result_text=str(result), artifact_id=artifact_id)
            if tool_name == "parse_polynomial_coeffs":
                coeffs = self._parse_polynomial_coeffs(
                    expression=str(normalized_args["expression"]),
                    variable=str(normalized_args.get("variable", "x")),
                )
                return self._success_result(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    result_text=json.dumps(coeffs, sort_keys=True),
                    artifact_id=artifact_id,
                )
            if tool_name == "count_substring":
                text = str(normalized_args["text"])
                substring = str(normalized_args["substring"])
                case_sensitive = bool(normalized_args.get("case_sensitive", True))
                if not case_sensitive:
                    text = text.casefold()
                    substring = substring.casefold()
                return self._success_result(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    result_text=str(text.count(substring)),
                    artifact_id=artifact_id,
                )
            if tool_name == "regex_extract":
                text = str(normalized_args["text"])
                pattern = str(normalized_args["pattern"])
                group = int(normalized_args.get("group", 0) or 0)
                all_matches = bool(normalized_args.get("all_matches", False))
                compiled = re.compile(pattern)
                try:
                    if all_matches:
                        matches = [match.group(group) for match in compiled.finditer(text)]
                        result_text = json.dumps(matches, ensure_ascii=True, sort_keys=True)
                    else:
                        match = compiled.search(text)
                        result_text = "" if match is None else str(match.group(group))
                except IndexError as exc:
                    return ToolExecutionResult(
                        tool_name=tool_name,
                        normalized_args=normalized_args,
                        result_text="",
                        success=False,
                        error=str(exc),
                        failure_class="invalid_tool_call",
                        rewrite_hint="Rewrite the regex group index or use all_matches=True if you need every match.",
                        from_cache=False,
                        artifact_id=artifact_id,
                    )
                return self._success_result(tool_name=tool_name, normalized_args=normalized_args, result_text=result_text, artifact_id=artifact_id)
            if tool_name == "json_query":
                result = self._json_query(json_text=str(normalized_args["json_text"]), path=str(normalized_args["path"]))
                return self._success_result(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    result_text=self._stringify_value(result),
                    artifact_id=artifact_id,
                )
            if tool_name == "set_compare":
                items_a = {str(item) for item in normalized_args.get("items_a", []) if str(item).strip()}
                items_b = {str(item) for item in normalized_args.get("items_b", []) if str(item).strip()}
                union_count = len(items_a | items_b)
                result = {
                    "intersection": sorted(items_a & items_b),
                    "only_a": sorted(items_a - items_b),
                    "only_b": sorted(items_b - items_a),
                    "jaccard": round((len(items_a & items_b) / union_count) if union_count > 0 else 1.0, 6),
                }
                return self._success_result(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    result_text=json.dumps(result, ensure_ascii=True, sort_keys=True),
                    artifact_id=artifact_id,
                )
            if tool_name == "periodic_table_lookup":
                element = self._lookup_element(str(normalized_args["query"]))
                if element is None:
                    raise ValueError(f"Unsupported or unknown element: {normalized_args['query']}")
                return self._success_result(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    result_text=json.dumps(element, ensure_ascii=True, sort_keys=True),
                    artifact_id=artifact_id,
                )
            if tool_name == "molecular_weight":
                result = self._molecular_weight(str(normalized_args["formula"]))
                return self._success_result(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    result_text=json.dumps(result, ensure_ascii=True, sort_keys=True),
                    artifact_id=artifact_id,
                )
            if tool_name == "codon_translate":
                result = self._translate_codons(
                    str(normalized_args["sequence"]),
                    stop_at_stop=bool(normalized_args.get("stop_at_stop", False)),
                )
                return self._success_result(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    result_text=json.dumps(result, ensure_ascii=True, sort_keys=True),
                    artifact_id=artifact_id,
                )
            if tool_name == "mendelian_cross":
                result = self._mendelian_cross(
                    str(normalized_args["parent_a"]),
                    str(normalized_args["parent_b"]),
                )
                return self._success_result(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    result_text=json.dumps(result, ensure_ascii=True, sort_keys=True),
                    artifact_id=artifact_id,
                )
            if tool_name == "truth_table":
                result = self._truth_table(str(normalized_args["expression"]))
                return self._success_result(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    result_text=json.dumps(result, ensure_ascii=True, sort_keys=True),
                    artifact_id=artifact_id,
                )
            if tool_name == "unit_convert":
                result = self._convert_unit(
                    float(normalized_args["value"]),
                    str(normalized_args["from_unit"]),
                    str(normalized_args["to_unit"]),
                )
                return self._success_result(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    result_text=json.dumps(result, ensure_ascii=True, sort_keys=True),
                    artifact_id=artifact_id,
                )
            if tool_name == "statistics_summary":
                result = self._statistics_summary([float(x) for x in normalized_args.get("values", [])])
                return self._success_result(
                    tool_name=tool_name,
                    normalized_args=normalized_args,
                    result_text=json.dumps(result, ensure_ascii=True, sort_keys=True),
                    artifact_id=artifact_id,
                )
            raise ValueError(f"Unknown tool: {tool_name}")
        except Exception as exc:
            return ToolExecutionResult(
                tool_name=tool_name,
                normalized_args=normalized_args,
                result_text="",
                success=False,
                error=str(exc),
                failure_class="tool_execution_error",
                rewrite_hint=None,
                from_cache=False,
                artifact_id=artifact_id,
            )

    def _success_result(
        self,
        *,
        tool_name: str,
        normalized_args: dict[str, object],
        result_text: str,
        artifact_id: str,
    ) -> ToolExecutionResult:
        return ToolExecutionResult(
            tool_name=tool_name,
            normalized_args=normalized_args,
            result_text=result_text,
            success=True,
            error=None,
            failure_class=None,
            rewrite_hint=None,
            from_cache=False,
            artifact_id=artifact_id,
        )


__all__ = [
    "ToolExecutionResult",
    "ToolFileCache",
    "ToolRegistry",
    "ToolValidationResult",
]
