from __future__ import annotations

import ast
import json
import math
import re
import subprocess
import sys
import textwrap

from src.orchestration.tool import Tool, ToolStage
from src.orchestration.schemas import OrchestrationState, ToolResult
from src.models.base_client import BaseLLMClient, ChatUsage

_CALC_BLOCK_RE = re.compile(r"\[\[calc\]\](.*?)\[\[/calc\]\]", re.IGNORECASE | re.DOTALL)
_CALC_LINE_RE = re.compile(r"^\s*(calc|calculate|math)\s*:\s*(.+)$", re.IGNORECASE)
_EVAL_CALL_RE = re.compile(r"\beval\s*\(", re.IGNORECASE)

_PY_BLOCK_RE = re.compile(r"\[\[python\]\](.*?)\[\[/python\]\]", re.IGNORECASE | re.DOTALL)
_PY_FENCE_RE = re.compile(r"```(?:python|py)\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_PY_LINE_RE = re.compile(r"^\s*python\s*:\s*(.+)$", re.IGNORECASE)

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)
_ALLOWED_FUNCS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "fabs": math.fabs,
    "floor": math.floor,
    "ceil": math.ceil,
    "abs": abs,
    "round": round,
}
_ALLOWED_NAMES = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}
_MAX_CALC_EXPONENT_ABS = 1000
_MAX_CALC_ABS_FLOAT = 1e100

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_block(text: str, pattern: re.Pattern[str]) -> str | None:
    match = pattern.search(text)
    if not match:
        return None
    return textwrap.dedent(match.group(1)).strip()


def _extract_calc_expression(text: str) -> str | None:
    block = _extract_block(text, _CALC_BLOCK_RE)
    if block:
        return block
    eval_expr = _extract_eval_expression(text)
    if eval_expr:
        return eval_expr
    for line in text.splitlines():
        match = _CALC_LINE_RE.match(line)
        if match:
            return match.group(2).strip()
    return None


def _extract_eval_expression(text: str) -> str | None:
    match = _EVAL_CALL_RE.search(text)
    if not match:
        return None
    start = match.end()
    depth = 1
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                expr = text[start:idx].strip()
                return expr or None
    return None


def _extract_python_code(text: str) -> str | None:
    block = _extract_block(text, _PY_BLOCK_RE)
    if block:
        return block
    fence = _extract_block(text, _PY_FENCE_RE)
    if fence:
        return fence
    for line in text.splitlines():
        match = _PY_LINE_RE.match(line)
        if match:
            return match.group(1).strip()
    return None


def _usage_dict(usage: ChatUsage | None) -> dict[str, int] | None:
    if usage is None:
        return None
    return {
        "input_tokens": int(usage.input_tokens or 0),
        "output_tokens": int(usage.output_tokens or 0),
        "total_tokens": int(usage.total_tokens or 0),
    }


def _extract_json(text: str) -> dict | None:
    match = _JSON_BLOCK_RE.search(text or "")
    if not match:
        return None
    blob = match.group(0)
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        return None


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _check_calc_number(_safe_eval(node.body))
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return _check_calc_number(float(node.value))
        raise ValueError("Unsupported constant type")
    if isinstance(node, ast.BinOp) and isinstance(node.op, _ALLOWED_BINOPS):
        if isinstance(node.op, ast.Pow):
            right = _safe_eval(node.right)
            _check_calc_exponent(right)
            left = _safe_eval(node.left)
            return _check_calc_number(left**right)
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        if isinstance(node.op, ast.Add):
            return _check_calc_number(left + right)
        if isinstance(node.op, ast.Sub):
            return _check_calc_number(left - right)
        if isinstance(node.op, ast.Mult):
            return _check_calc_number(left * right)
        if isinstance(node.op, ast.Div):
            return _check_calc_number(left / right)
        if isinstance(node.op, ast.Mod):
            return _check_calc_number(left % right)
        if isinstance(node.op, ast.FloorDiv):
            return _check_calc_number(left // right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, _ALLOWED_UNARYOPS):
        operand = _safe_eval(node.operand)
        return _check_calc_number(operand if isinstance(node.op, ast.UAdd) else -operand)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only simple function calls allowed")
        func = _ALLOWED_FUNCS.get(node.func.id)
        if func is None:
            raise ValueError(f"Function not allowed: {node.func.id}")
        if node.keywords:
            raise ValueError("Keyword arguments are not allowed")
        args = [_safe_eval(arg) for arg in node.args]
        return _check_calc_number(float(func(*args)))
    if isinstance(node, ast.Name):
        if node.id in _ALLOWED_NAMES:
            return float(_ALLOWED_NAMES[node.id])
        raise ValueError(f"Name not allowed: {node.id}")
    raise ValueError("Unsupported expression")


def _check_calc_exponent(value: float) -> None:
    if not math.isfinite(value):
        raise ValueError("Power exponent must be finite")
    if abs(value) > _MAX_CALC_EXPONENT_ABS:
        raise ValueError(f"Power exponent is too large for calculator expansion; max absolute exponent is {_MAX_CALC_EXPONENT_ABS}")


def _check_calc_number(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Calculator result must be finite")
    if abs(value) > _MAX_CALC_ABS_FLOAT:
        raise ValueError(f"Calculator result is too large; max absolute value is {_MAX_CALC_ABS_FLOAT:g}")
    return value


def _eval_expression(expr: str) -> float:
    parsed = ast.parse(expr, mode="eval")
    return _safe_eval(parsed)


def _clip(text: str, max_chars: int | None) -> str:
    if max_chars is None or len(text) <= max_chars:
        return text
    clipped = text[:max_chars].rstrip()
    return f"{clipped}\n...[truncated]"


class CalculatorTool(Tool):
    name = "calculator"

    def __init__(self, stage: ToolStage = "pre"):
        self.stage = stage

    def run(self, state: OrchestrationState) -> ToolResult:
        expr = _extract_calc_expression(state.question)
        if not expr:
            return ToolResult(
                name=self.name,
                success=True,
                skipped=True,
                metadata={"reason": "no calc expression"},
            )
        try:
            result = _eval_expression(expr)
        except Exception as exc:
            err = f"Calculator error: {exc}"
            state.tool_outputs[self.name] = {"expression": expr, "error": err}
            return ToolResult(
                name=self.name,
                success=False,
                error=err,
                metadata={"expression": expr},
            )

        payload = {"expression": expr, "result": result}
        state.tool_outputs[self.name] = payload
        state.context_blocks.append(f"[calculator]\nexpression: {expr}\nresult: {result}")
        return ToolResult(
            name=self.name,
            success=True,
            output=payload,
            metadata={"expression": expr},
        )


class CodeExecutionTool(Tool):
    name = "code_execution"

    def __init__(
        self,
        stage: ToolStage = "pre",
        timeout_s: float = 6.0,
        max_output_chars: int | None = 4000,
        max_code_chars: int | None = 2000,
    ):
        self.stage = stage
        self.timeout_s = float(timeout_s)
        self.max_output_chars = max_output_chars
        self.max_code_chars = max_code_chars

    def run(self, state: OrchestrationState) -> ToolResult:
        extracted = _extract_python_code(state.question)
        if not extracted:
            return ToolResult(
                name=self.name,
                success=True,
                skipped=True,
                metadata={"reason": "no python code"},
            )
        raw_code = textwrap.dedent(extracted).strip()
        code_for_context = raw_code
        if self.max_code_chars is not None:
            code_for_context = _clip(raw_code, self.max_code_chars)

        try:
            completed = subprocess.run(
                [sys.executable, "-I", "-c", raw_code],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            err = f"Code execution timed out after {self.timeout_s:.1f}s"
            state.tool_outputs[self.name] = {"code": code_for_context, "error": err}
            return ToolResult(
                name=self.name,
                success=False,
                error=err,
                metadata={"timeout_s": self.timeout_s},
            )

        stdout = _clip(completed.stdout or "", self.max_output_chars)
        stderr = _clip(completed.stderr or "", self.max_output_chars)
        payload = {
            "code": code_for_context,
            "exit_code": completed.returncode,
            "stdout": stdout,
            "stderr": stderr,
        }
        state.tool_outputs[self.name] = payload

        context_parts = ["[python]", "code:", code_for_context]
        if stdout:
            context_parts.extend(["stdout:", stdout])
        if stderr:
            context_parts.extend(["stderr:", stderr])
        context_parts.append(f"exit_code: {completed.returncode}")
        state.context_blocks.append("\n".join(context_parts))

        success = completed.returncode == 0
        error = None
        if not success:
            error = stderr or f"Non-zero exit code: {completed.returncode}"
        return ToolResult(
            name=self.name,
            success=success,
            output=payload,
            error=error,
            metadata={"timeout_s": self.timeout_s, "exit_code": completed.returncode},
        )


class ReasoningTool(Tool):
    name = "reasoning"

    def __init__(
        self,
        client: BaseLLMClient,
        stage: ToolStage = "pre",
        include_in_context: bool = True,
        max_steps: int = 5,
        max_tokens: int = 200,
        temperature: float = 0.2,
    ):
        self.client = client
        self.stage = stage
        self.include_in_context = bool(include_in_context)
        self.max_steps = int(max_steps)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)

    def run(self, state: OrchestrationState) -> ToolResult:
        context = "\n\n".join([c for c in state.context_blocks if c]).strip()
        system = (
            "You are a reasoning module. Provide a concise plan to answer the question. "
            "Do not solve the problem. Keep the plan short and actionable."
        )
        user = (
            f"Question:\n{state.question}\n\n"
            f"Context:\n{context or '[no context]'}\n\n"
            f"Return JSON with keys: plan (list of <= {self.max_steps} steps), "
            "tool_hints (list), assumptions (list)."
        )
        try:
            result = self.client.chat_with_meta(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
        except Exception as exc:
            err = f"Reasoning tool error: {exc}"
            state.tool_outputs[self.name] = {"error": err}
            return ToolResult(name=self.name, success=False, error=err)

        parsed = _extract_json(result.text)
        payload = {"raw": result.text, "parsed": parsed}
        state.tool_outputs[self.name] = payload

        if self.include_in_context:
            if parsed:
                plan = parsed.get("plan")
                tool_hints = parsed.get("tool_hints")
                assumptions = parsed.get("assumptions")
                block = ["[reasoning_plan]"]
                if plan:
                    block.append("steps: " + "; ".join(str(s) for s in plan))
                if tool_hints:
                    block.append("tool_hints: " + ", ".join(str(s) for s in tool_hints))
                if assumptions:
                    block.append("assumptions: " + "; ".join(str(s) for s in assumptions))
                state.context_blocks.append("\n".join(block))
            else:
                state.context_blocks.append(f"[reasoning_plan]\n{result.text.strip()}")

        return ToolResult(
            name=self.name,
            success=True,
            output=payload,
            metadata={
                "parsed": parsed is not None,
                "usage": _usage_dict(result.usage),
                "model": result.model,
            },
        )


class VerificationTool(Tool):
    name = "verification"

    def __init__(
        self,
        client: BaseLLMClient,
        stage: ToolStage = "post",
        max_tokens: int = 220,
        temperature: float = 0.0,
    ):
        self.client = client
        self.stage = stage
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)

    def run(self, state: OrchestrationState) -> ToolResult:
        if not state.llm_response:
            return ToolResult(
                name=self.name,
                success=True,
                skipped=True,
                metadata={"reason": "no llm response"},
            )
        context = "\n\n".join([c for c in state.context_blocks if c]).strip()
        system = (
            "You are a verification module. Judge whether the answer is supported by the context. "
            "If context is missing or insufficient, say so. Be strict."
        )
        user = (
            f"Question:\n{state.question}\n\n"
            f"Answer:\n{state.llm_response}\n\n"
            f"Context:\n{context or '[no context]'}\n\n"
            "Return JSON with keys: verdict (supported|partial|unsupported), "
            "confidence (0-1), issues (list), missing_evidence (list), "
            "suggested_correction (string or null)."
        )
        try:
            result = self.client.chat_with_meta(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
        except Exception as exc:
            err = f"Verification tool error: {exc}"
            state.tool_outputs[self.name] = {"error": err}
            return ToolResult(name=self.name, success=False, error=err)

        parsed = _extract_json(result.text)
        payload = {"raw": result.text, "parsed": parsed}
        state.tool_outputs[self.name] = payload

        return ToolResult(
            name=self.name,
            success=True,
            output=payload,
            metadata={
                "parsed": parsed is not None,
                "usage": _usage_dict(result.usage),
                "model": result.model,
            },
        )
