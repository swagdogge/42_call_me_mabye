"""Schema compiler — builds a byte-level regex pattern from function
definitions.

Instead of constructing an explicit DFA with ``State`` objects, this module
generates a single regular expression (in *bytes* mode) that accepts exactly
the set of valid JSON function-call outputs.
"""

from __future__ import annotations

import itertools
import re as std_re
from typing import Literal

from pydantic import BaseModel


# ---------------------------------------------------------------------------
#  Pydantic models for function definitions
# ---------------------------------------------------------------------------

class Parameter(BaseModel):
    """A single parameter of a function definition.

    Attributes:
        type: The expected JSON type of the parameter value.
    """
    type: Literal["string", "number", "boolean"]


class ReturnType(BaseModel):
    """The return type of a function definition.

    Attributes:
        type: The expected JSON type of the return value.
    """
    type: Literal["string", "number", "boolean"]


class FunctionDefinition(BaseModel):
    """Describes one callable function that the LLM may invoke.

    Attributes:
        name: Unique function identifier.
        description: Human-readable description of what the function does.
        parameters: Map of parameter names to their type definitions.
        returns: The return type of the function.
    """
    name: str
    description: str
    parameters: dict[str, Parameter]
    returns: ReturnType


# ---------------------------------------------------------------------------
#  Schema -> regex compiler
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
    """Compiles a list of function definitions into a regex pattern.

    The resulting regex matches JSON objects of the form
    ``{"fn_name":"<name>","args":{<key>:<value>,...}}`` where
    the arguments may appear in any order.
    """

    def __init__(self, functions: list[FunctionDefinition]) -> None:
        """Initialise with the list of available function definitions.

        Args:
            functions: The parsed function definitions to compile.
        """
        self.functions = functions

    def compile(self) -> bytes:
        """Build and return the combined bytes regex pattern.

        Returns:
            A compiled-ready bytes regex that matches any valid
            function-call JSON.
        """
        fn_patterns: list[bytes] = []
        for fn in self.functions:
            fn_pat = self._compile_one(fn)
            fn_patterns.append(fn_pat)
        return rb"(?:" + rb"|".join(fn_patterns) + rb")"

    @staticmethod
    def _compile_one(fn: FunctionDefinition) -> bytes:
        """Build a regex for a single function definition.

        The argument portion accepts key-value pairs in any order
        by generating all permutations.

        Args:
            fn: The function definition to compile.

        Returns:
            A bytes regex pattern for this specific function.
        """
        fn_name = std_re.escape(fn.name).encode("ascii")

        arg_segments: list[bytes] = []
        for arg_name, arg_param in fn.parameters.items():
            key_escaped = std_re.escape(f'"{arg_name}":').encode("ascii")
            val_pat = _TYPE_PATTERNS[arg_param.type]
            arg_segments.append(key_escaped + val_pat)

        if len(arg_segments) <= 1:
            args_pat = b",".join(arg_segments)
        else:
            perms = [
                b",".join(perm)
                for perm in itertools.permutations(arg_segments)
            ]
            args_pat = b"(?:" + b"|".join(perms) + b")"

        return (
            rb'\{"fn_name":"' + fn_name
            + rb'","args":\{' + args_pat
            + rb'\}\}'
        )
