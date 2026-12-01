"""Rust-backed core for huginn.

Submodules map 1:1 to Rust crates under `crates/`:

- `huginn_core.tokenizer` -> `crates/tokenizer`
"""

from huginn_core import tokenizer

__all__ = ["tokenizer"]
