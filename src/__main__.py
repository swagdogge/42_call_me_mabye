"""Entry point for the constrained-decoding function-calling pipeline.

The pipeline:
1. Loads function definitions and test prompts from JSON files.
2. Compiles the function schemas into a byte-level regex.
3. For each prompt, runs constrained generation to produce
   a valid JSON function-call object.
4. Writes the collected results to an output JSON file.
"""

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
    "If you need to write a regular expression, "
    "DO NOT use JavaScript regex delimiters like /.../g. "
    "Just output the raw Python pattern. "
    "If your pattern requires backslashes "
    r"(like \w or \b), you MUST double-escape "
    r"them (e.g. \\w) because this is a JSON string."
)


def _build_prompt(prompt_text: str, funcs_json_str: str) -> str:
    """Assemble the complete model prompt using the Qwen chat template.

    Args:
        prompt_text: The user's natural-language request.
        funcs_json_str: JSON string of available function definitions.

    Returns:
        The full prompt string with system and user messages.
    """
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
    """Build and return the CLI argument parser.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        description="Constrained decoding for LLM function calling.",
    )
    parser.add_argument(
        "--functions_definition",
        default="data/input/function_definitions.json",
        metavar="PATH",
        help="Path to the function-definitions JSON file "
             "(default: data/input/function_definitions.json).",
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


def _load_json(path: str | Path) -> Any:
    """Load and parse a JSON file.

    Args:
        path: Path to the JSON file.

    Returns:
        Parsed JSON data.

    Exits on error for missing files, invalid JSON, or I/O errors.
    """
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
    """Write data as JSON to a file.

    Args:
        data: The data to serialize.
        path: Destination file path. Parent directories are created
              automatically.
    """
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
    """Run the constrained-decoding function-calling pipeline."""
    start = time()
    args = _build_parser().parse_args()

    # --- Load and validate inputs ---
    funcs_json = _load_json(args.functions_definition)
    try:
        adapter = TypeAdapter(list[FunctionDefinition])
        functions = adapter.validate_python(funcs_json)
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

    generator = ConstrainedGenerator(
        llm=llm, schema_pattern=schema_pattern, vocab_bytes=vocab_bytes,
    )
    funcs_json_str = json.dumps(funcs_json, indent=2)

    # --- Run prompts ---
    results: list[dict[str, Any]] = []
    for idx, item in enumerate(prompts_raw):
        if not isinstance(item, dict) or "prompt" not in item:
            msg = f"Warning: skipping malformed item at index {idx}: {item!r}"
            print(msg, file=sys.stderr)
            continue

        prompt_text: str = item["prompt"]
        elapsed = f"{round(time() - start)}s"
        print(f'  [{elapsed}] Prompt {idx + 1}: "{prompt_text}"')

        try:
            prompt = _build_prompt(prompt_text, funcs_json_str)
            response = generator.generate(prompt, max_tokens=args.max_tokens)
            parsed = json.loads(response)
        except json.JSONDecodeError as e:
            err = (
                f"Error: invalid JSON output for {prompt_text!r}"
                f" — {e}\n  Output: {response!r}"
            )
            print(err, file=sys.stderr)
            continue
        except Exception as e:
            err2 = f"Error: generation failed for {prompt_text!r} — {e}"
            print(err2, file=sys.stderr)
            continue

        results.append({
            "prompt": prompt_text,
            "name": parsed.get("fn_name", ""),
            "parameters": parsed.get("args", {}),
        })

    _write_json(results, args.output)
    out = (
        f"Done — {len(results)} results written to"
        f" {Path(args.output).resolve()} ({round(time() - start)}s)"
    )
    print(out)


if __name__ == "__main__":
    main()
