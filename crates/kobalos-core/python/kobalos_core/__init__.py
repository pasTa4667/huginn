"""Rust-backed core for kobalos.

Submodules map 1:1 to Rust crates under `crates/`:

- `kobalos_core.tokenizer` -> `crates/tokenizer`
"""

from kobalos_core import tokenizer

__all__ = ["tokenizer"]
