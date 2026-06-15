"""Entry point for the constrained‑decoding function‑calling pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any
from time import time

import llm_sdk
from llm_sdk import Small_LLM_Model

from src.generator import ConstrainedGenerator
from src.schema_compiler import AllFunctions, SchemaCompiler
from src.vocab import load_vocab_bytes


# ---------------------------------------------------------------------------
#  Prompt templates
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
    "(like \\w or \\b), you MUST double-escape "
    "them (e.g. \\\\w) because this is a JSON string."
)


def build_full_prompt(prompt_text: str, funcs_json_str: str) -> str:
    """Assemble the complete model prompt using the Qwen chat template."""
    system = _SYSTEM_PROMPT.format(functions=funcs_json_str)
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{prompt_text}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


# ---------------------------------------------------------------------------
#  Argument parser
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Constrained decoding for LLM function calling.",
    )
    parser.add_argument(
        "--functions_definition",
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
#  File I/O helpers
# ---------------------------------------------------------------------------

def _load_json(path_str: str) -> Any:
    path = Path(path_str)
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: file not found — {path.resolve()}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(
            f"Error: invalid JSON in {path.resolve()} — {e}",
            file=sys.stderr,
        )
        sys.exit(1)
    except OSError as e:
        print(f"Error: cannot read {path.resolve()} — {e}", file=sys.stderr)
        sys.exit(1)


def _write_json(data: Any, path_str: str) -> None:
    path = Path(path_str)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except OSError as e:
        print(
            f"Error: cannot write to {path.resolve()} — {e}",
            file=sys.stderr,
        )
        sys.exit(1)


# ---------------------------------------------------------------------------
#  Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    print("Hello!")
    start_time = time()
    parser = _build_parser()
    args = parser.parse_args()

    funcs_json = _load_json(args.functions_definition)
    try:
        functions = AllFunctions.model_validate({"funcs": funcs_json})
    except Exception as e:
        print(
            f"Error: invalid function definition schema — {e}",
            file=sys.stderr,
        )
        sys.exit(1)

    prompts_raw = _load_json(args.input)
    if not isinstance(prompts_raw, list):
        print(
            "Error: input file must contain a JSON array.",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        llm: Small_LLM_Model = llm_sdk.Small_LLM_Model()
    except Exception as e:
        print(f"Error: failed to load LLM — {e}", file=sys.stderr)
        sys.exit(1)

    try:
        vocab_path = llm.get_path_to_vocab_file()
        vocab_bytes = load_vocab_bytes(vocab_path)
    except Exception as e:
        print(f"Error: failed to load vocabulary — {e}", file=sys.stderr)
        sys.exit(1)

    try:
        compiler = SchemaCompiler(functions)
        schema_pattern = compiler.compile()
    except Exception as e:
        print(f"Error: schema compilation failed — {e}", file=sys.stderr)
        sys.exit(1)

    generator = ConstrainedGenerator(
        llm=llm,
        schema_pattern=schema_pattern,
        vocab_bytes=vocab_bytes,
    )

    funcs_json_str = json.dumps(funcs_json, indent=2)
    results: list[dict[str, Any]] = []

    for idx, item in enumerate(prompts_raw):

        if not isinstance(item, dict) or "prompt" not in item:
            print(
                f"Warning: skipping malformed item at index {idx}: {item!r}",
                file=sys.stderr,
            )
            continue

        prompt_text: str = item["prompt"]
        print(f" Working on prompt {idx + 1}: \"{prompt_text}\" ({round(time() - start_time)} seconds passed since program start)")
        formatted = build_full_prompt(prompt_text, funcs_json_str)

        try:
            response = generator.generate(
                formatted, max_tokens=args.max_tokens,
            )
        except Exception as e:
            print(
                f"Error: generation failed for prompt {prompt_text!r} — {e}",
                file=sys.stderr,
            )
            continue

        try:
            parsed = json.loads(response)
        except json.JSONDecodeError as e:
            print(
                f"Error: generated output is not valid JSON for prompt "
                f"{prompt_text!r} — {e}\n  Output: {response!r}",
                file=sys.stderr,
            )
            continue

        results.append({
            "prompt": prompt_text,
            "name": parsed.get("fn_name", ""),
            "parameters": parsed.get("args", {}),
        })

    _write_json(results, args.output)
    print(
        f"Done — processed {len(results)} prompts in {round(time() - start_time)} seconds, "
        f"results written to {Path(args.output).resolve()}",
    )


if __name__ == "__main__":
    main()
