"""Vocabulary loading — token string to raw bytes.

Qwen's ``vocab.json`` uses the GPT‑2 byte‑level BPE encoding scheme:
printable ASCII (``0x21``–``0x7E``) and Latin‑1 supplement bytes
(``0xA1``–``0xAC``, ``0xAE``–``0xFF``) map to their Unicode code point.
The remaining bytes (control codes + DEL) map to consecutive Private Use
Area code points starting at ``U+0100``.
"""

from __future__ import annotations

import json


def _build_byte_to_unicode() -> dict[int, str]:
    safe: set[int] = {
        *range(0x21, 0x7F),
        *range(0xA1, 0xAD),
        *range(0xAE, 0x100),
    }
    mapping: dict[int, str] = {}
    next_private = 0x100
    for byte in range(256):
        if byte in safe:
            mapping[byte] = chr(byte)
        else:
            mapping[byte] = chr(next_private)
            next_private += 1
    return mapping


_BYTE_TO_UNI: dict[int, str] = _build_byte_to_unicode()
_UNI_TO_BYTE: dict[str, int] = {v: k for k, v in _BYTE_TO_UNI.items()}


def load_vocab_bytes(path: str) -> dict[int, bytes]:
    with open(path, encoding="utf-8") as f:
        raw: dict[str, int] = json.load(f)
    result: dict[int, bytes] = {}
    for token_str, token_id in raw.items():
        result[token_id] = bytes(
            _UNI_TO_BYTE.get(ch, 0) for ch in token_str
        )
    return result
