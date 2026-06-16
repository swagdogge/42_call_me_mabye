"""Entry point for the constrained-decoding function-calling pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import time
from typing import Any

import llm_sdk
from llm_sdk import Small_LLM_Model
from pydantic import TypeAdapter

from src.generator import ConstrainedGenerator
from src.regexer import FunctionDefinition, SchemaCompiler
from src.vocab import load_vocab_bytes


# ---------------------------------------------------------------------------
#  Prompt template
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a reliable function calling assistant. "
    "You have access to the following functions:\n"
    "{functions}\n\n"
    "You must output ONLY a valid JSON object representing a "
    'function call. Start exactly with {{"fn_name":...\n'
    "CRITICAL: If you need to write a regular expression, "
    "DO NOT use JavaScript regex delimiters like /.../g. "
    "Just output the raw Python pattern. "
    "If your pattern requires backslashes "
    r"(like \w or \b), you MUST double-escape "
    r"them (e.g. \\w) because this is a JSON string."
)


def _build_prompt(prompt_text: str, funcs_json_str: str) -> str:
    """Assemble the complete model prompt using the Qwen chat template."""
    system = _SYSTEM_PROMPT.format(functions=funcs_json_str)
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{prompt_text}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Constrained decoding for LLM function calling.",
    )
    parser.add_argument(
        "--functions-definition",
        default="data/input/functions_definition.json",
        metavar="PATH",
        help="Path to the function-definitions JSON file "
             "(default: data/input/functions_definition.json).",
    )
    parser.add_argument(
        "--input",
        default="data/input/function_calling_tests.json",
        metavar="PATH",
        help="Path to the test prompts JSON file "
             "(default: data/input/function_calling_tests.json).",
    )
    parser.add_argument(
        "--output",
        default="data/output/function_calling_results.json",
        metavar="PATH",
        help="Path for the output results JSON file "
             "(default: data/output/function_calling_results.json).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=150,
        metavar="N",
        help="Maximum tokens to generate per prompt (default: 150).",
    )
    return parser


# ---------------------------------------------------------------------------
#  File I/O
# ---------------------------------------------------------------------------

def _load_json(path: str | Path) -> Any:
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        sys.exit(f"Error: file not found — {path.resolve()}")
    except json.JSONDecodeError as e:
        sys.exit(f"Error: invalid JSON in {path.resolve()} — {e}")
    except OSError as e:
        sys.exit(f"Error: cannot read {path.resolve()} — {e}")


def _write_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError as e:
        sys.exit(f"Error: cannot write to {path.resolve()} — {e}")


# ---------------------------------------------------------------------------
#  Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    start = time()
    args = _build_parser().parse_args()

    # --- Load and validate inputs ---
    funcs_json = _load_json(args.functions_definition)
    try:
        functions = TypeAdapter(list[FunctionDefinition]).validate_python(funcs_json)
    except Exception as e:
        sys.exit(f"Error: invalid function definition schema — {e}")

    prompts_raw = _load_json(args.input)
    if not isinstance(prompts_raw, list):
        sys.exit("Error: input file must contain a JSON array.")

    # --- Initialise model and generator ---
    try:
        llm: Small_LLM_Model = llm_sdk.Small_LLM_Model()
        vocab_bytes = load_vocab_bytes(llm.get_path_to_vocab_file())
        schema_pattern = SchemaCompiler(functions).compile()
    except Exception as e:
        sys.exit(f"Error: setup failed — {e}")

    generator = ConstrainedGenerator(llm=llm, schema_pattern=schema_pattern, vocab_bytes=vocab_bytes)
    funcs_json_str = json.dumps(funcs_json, indent=2)

    # --- Run prompts ---
    results: list[dict[str, Any]] = []
    for idx, item in enumerate(prompts_raw):
        if not isinstance(item, dict) or "prompt" not in item:
            print(f"Warning: skipping malformed item at index {idx}: {item!r}", file=sys.stderr)
            continue

        prompt_text: str = item["prompt"]
        elapsed = f"{round(time() - start)}s"
        print(f'  [{elapsed}] Prompt {idx + 1}: "{prompt_text}"')

        try:
            response = generator.generate(_build_prompt(prompt_text, funcs_json_str), max_tokens=args.max_tokens)
            parsed = json.loads(response)
        except json.JSONDecodeError as e:
            print(f"Error: invalid JSON output for {prompt_text!r} — {e}\n  Output: {response!r}", file=sys.stderr)
            continue
        except Exception as e:
            print(f"Error: generation failed for {prompt_text!r} — {e}", file=sys.stderr)
            continue

        results.append({
            "prompt": prompt_text,
            "name": parsed.get("fn_name", ""),
            "parameters": parsed.get("args", {}),
        })

    _write_json(results, args.output)
    print(f"Done — {len(results)} results written to {Path(args.output).resolve()} ({round(time() - start)}s)")


if __name__ == "__main__":
    main()