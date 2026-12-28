"""LiveCodeBench-style Python code execution evaluation wrapper for LUMEN."""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lumen.eval.base import EvalTaskResult, LumenTorchEvaluator

_FENCED_PY_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
_UNCLOSED_PY_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*)", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class CodeProblem:
    """Single Python code generation problem with unit-test assertions."""

    task_id: str
    prompt: str
    test_code: str


_DEFAULT_CODE_PROBLEMS: tuple[CodeProblem, ...] = (
    CodeProblem(
        task_id="add_two",
        prompt=(
            "Write a Python function `add(a, b)` that returns the sum of `a` and `b`.\n"
            "Respond with a single Python code block."
        ),
        test_code="assert add(2, 3) == 5\nassert add(-1, 1) == 0\nassert add(0, 0) == 0\n",
    ),
    CodeProblem(
        task_id="is_even",
        prompt=(
            "Write a Python function `is_even(n)` that returns True if integer `n` is even.\n"
            "Respond with a single Python code block."
        ),
        test_code="assert is_even(4) is True\nassert is_even(3) is False\nassert is_even(0) is True\n",
    ),
)


class LiveCodeBenchAdapter:
    """Offline LiveCodeBench-style adapter executing Python code in isolated subprocesses."""

    name: str = "livecodebench"

    def __init__(
        self,
        problems: Sequence[CodeProblem] = _DEFAULT_CODE_PROBLEMS,
        timeout_s: float = 5.0,
        *,
        max_new_tokens: int = 128,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s}")
        self._problems = tuple(problems)
        self._timeout_s = float(timeout_s)
        self._max_new_tokens = max_new_tokens

    @staticmethod
    def extract_python_code(text: str) -> str:
        """Extract Python code from the first fenced block, falling back to stripped text."""
        match = _FENCED_PY_RE.search(text)
        if match is not None:
            return match.group(1).strip()
        unclosed = _UNCLOSED_PY_RE.search(text)
        if unclosed is not None:
            return unclosed.group(1).strip()
        return text.strip()

    @staticmethod
    def run_python_tests(
        code: str,
        test_code: str,
        timeout_s: float = 5.0,
    ) -> tuple[bool, str]:
        """Run ``code`` followed by ``test_code`` using ``sys.executable -I`` with timeout."""
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s}")

        parts = [part for part in (code, test_code) if part.strip()]
        script_source = "\n\n".join(parts) + "\n"

        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "solution.py"
            script_path.write_text(script_source, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(script_path)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_s,
                    cwd=tmpdir,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return False, "timeout"
            except OSError as exc:
                return False, f"os_error: {exc}"

        if proc.returncode == 0:
            return True, "passed"
        stderr = (proc.stderr or "").strip()
        stdout = (proc.stdout or "").strip()
        diagnostic = stderr or stdout or f"exit_code={proc.returncode}"
        return False, diagnostic

    def evaluate(
        self,
        evaluator: LumenTorchEvaluator,
        *,
        smoke: bool = False,
    ) -> list[EvalTaskResult]:
        """Run ``pass_at_1`` evaluation across configured Python problems."""
        selected = self._problems[:2] if smoke else self._problems
        max_toks = min(self._max_new_tokens, 16) if smoke else self._max_new_tokens

        passed = 0
        details: list[dict[str, Any]] = []
        for problem in selected:
            raw_output = evaluator.generate(problem.prompt, max_new_tokens=max_toks)
            code = self.extract_python_code(raw_output)
            ok, reason = self.run_python_tests(code, problem.test_code, timeout_s=self._timeout_s)
            if ok:
                passed += 1
            details.append(
                {
                    "task_id": problem.task_id,
                    "passed": ok,
                    "reason": reason[:500],
                    "extracted_code": code[:500],
                }
            )

        score = passed / len(selected) if selected else 0.0
        return [
            EvalTaskResult(
                suite=self.name,
                task="pass_at_1",
                metrics={"pass_at_1": float(score)},
                num_samples=len(selected),
                details=details,
            )
        ]
