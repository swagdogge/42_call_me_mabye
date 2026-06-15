"""Schema compiler — builds a byte‑level regex pattern from function
definitions.

Instead of constructing an explicit DFA with ``State`` objects, this module
generates a single regular expression (in *bytes* mode) that accepts exactly
the set of valid JSON function‑call outputs.
"""

from __future__ import annotations

import re as std_re
from typing import Literal

from pydantic import BaseModel


# ---------------------------------------------------------------------------
#  Pydantic models for function definitions
# ---------------------------------------------------------------------------

class Parameter(BaseModel):
    """A single parameter of a function definition."""
    type: Literal["string", "number", "boolean"]


class ReturnType(BaseModel):
    """The return type of a function definition."""
    type: Literal["string", "number", "boolean"]


class FunctionDefinition(BaseModel):
    """Describes one callable function that the LLM may invoke."""
    name: str
    parameters: dict[str, Parameter]
    returns: ReturnType


class AllFunctions(BaseModel):
    """Container for a list of function definitions."""
    funcs: list[FunctionDefinition]


# ---------------------------------------------------------------------------
#  Schema → regex compiler
# ---------------------------------------------------------------------------

_TYPE_PATTERNS: dict[str, bytes] = {
    "number": (
        rb"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?"
    ),
    "string": (
        rb'"(?:[^"\\]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"'
    ),
    "boolean": (
        rb"true|false"
    ),
}


class SchemaCompiler:
    """Compiles a list of function definitions into a regex pattern."""

    def __init__(self, functions: AllFunctions) -> None:
        self.functions = functions.funcs

    def compile(self) -> bytes:
        """Build and return the combined bytes regex pattern."""
        fn_patterns: list[bytes] = []
        for fn in self.functions:
            fn_pat = self._compile_one(fn)
            fn_patterns.append(fn_pat)
        return rb"(?:" + rb"|".join(fn_patterns) + rb")"

    def _compile_one(self, fn: FunctionDefinition) -> bytes:
        fn_name = std_re.escape(fn.name).encode("ascii")

        arg_segments: list[bytes] = []
        for arg_name, arg_param in fn.parameters.items():
            key_escaped = std_re.escape(f'"{arg_name}":').encode("ascii")
            val_pat = _TYPE_PATTERNS[arg_param.type]
            arg_segments.append(key_escaped + val_pat)

        args_comma = rb",".join(arg_segments)

        return (
            rb'\{"fn_name":"' + fn_name
            + rb'","args":\{' + args_comma
            + rb'\}\}'
        )
