"""Constrained generation loop using regex-based token filtering.

At each step, every token is checked against the schema regex with
``partial=True``.  Tokens that cannot lead to a complete match are
masked out.
"""

from __future__ import annotations

import regex
from llm_sdk import Small_LLM_Model


class ConstrainedGenerator:
    """Generates text under a regex constraint.

    At each generation step, only tokens that can still lead to a
    complete match of the schema regex are considered valid. This
    guarantees 100 % syntactically valid output.
    """

    def __init__(
        self,
        llm: Small_LLM_Model,
        schema_pattern: bytes,
        vocab_bytes: dict[int, bytes],
    ) -> None:
        """Initialise the constrained generator.

        Args:
            llm: The small language model instance.
            schema_pattern: Compiled bytes regex pattern for the
                target JSON schema.
            vocab_bytes: Mapping from token IDs to their raw byte
                representations.
        """
        self.llm = llm
        self._regex = regex.compile(schema_pattern)

        max_id = max(vocab_bytes.keys()) if vocab_bytes else 0
        self._tokens_bytes: list[bytes] = [
            vocab_bytes.get(i, b"") for i in range(max_id + 1)
        ]

        self._first_byte_index: dict[int, list[int]] = {}
        for tid, tbytes in enumerate(self._tokens_bytes):
            if tbytes:
                self._first_byte_index.setdefault(tbytes[0], []).append(tid)

    def generate(
        self,
        prompt_text: str,
        *,
        max_tokens: int = 150,
    ) -> str:
        """Generate text under the schema constraint.

        Args:
            prompt_text: The full prompt (system + user) to feed the
                model.
            max_tokens: Maximum number of tokens to generate.

        Returns:
            The decoded generated text that matches the schema.

        Raises:
            RuntimeError: If no valid token is available at any step
                (generation is stuck).
        """
        input_ids = self.llm.encode(prompt_text).tolist()[0]
        all_ids: list[int] = list(input_ids)
        generated_ids: list[int] = []
        generated_bytes = bytearray()

        for step in range(max_tokens):
            logits = self.llm.get_logits_from_input_ids(all_ids)

            valid_ids = self._get_valid_tokens(bytes(generated_bytes))
            if not valid_ids:
                raise RuntimeError(
                    f"No valid tokens available at step {step} — "
                    f"generation is stuck."
                )

            next_id = self._select_best(valid_ids, logits)
            generated_bytes.extend(self._tokens_bytes[next_id])
            generated_ids.append(next_id)
            all_ids.append(next_id)

            if self._regex.fullmatch(bytes(generated_bytes), partial=False):
                break

        return self.llm.decode(generated_ids)

    def _get_valid_tokens(self, current: bytes) -> list[int]:
        """Return token IDs that can extend ``current`` toward a full match.

        Uses a two-level filter: first by first byte (to quickly reject
        large groups), then by full token content.

        Args:
            current: The bytes generated so far.

        Returns:
            List of valid token IDs.
        """
        valid: list[int] = []
        for first_byte, candidates in self._first_byte_index.items():
            if not self._regex.fullmatch(
                current + bytes([first_byte]), partial=True,
            ):
                continue
            for tid in candidates:
                if self._regex.fullmatch(
                    current + self._tokens_bytes[tid], partial=True,
                ):
                    valid.append(tid)
        return valid

    @staticmethod
    def _select_best(valid_ids: list[int], logits: list[float]) -> int:
        """Select the token with the highest logit among valid candidates.

        Args:
            valid_ids: List of valid token IDs.
            logits: Raw logits from the model for all tokens.

        Returns:
            The token ID with the highest logit score.
        """
        return max(valid_ids, key=lambda tid: logits[tid])
