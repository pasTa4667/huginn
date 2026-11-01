//! Python bindings for the kobalos Rust crates.
//!
//! Each Rust crate gets its own submodule here (`tokenizer` today; `embedding`,
//! `tensor`, ... later). The Python side (`python/kobalos_core/`) re-exports
//! these under a stable namespace.

mod tokenizer;

use pyo3::prelude::*;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    tokenizer::register(m)?;
    Ok(())
}
