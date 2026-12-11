//! Runtime timeline: a fake forward pass (the model-like shapes in sequence, three times)
//! under a `tracing-chrome` layer. Writes `data/kernels/trace.json` at the workspace root;
//! open it at https://ui.perfetto.dev. Each `matmul()` call is one span with its variant
//! and dimensions as arguments, nested under a `forward` span per pass.
//!
//! `cargo run -p kernels --release --features trace --example trace`

use std::path::Path;

use anyhow::{Context, Result};
use kernels::matmul::matmul;
use kernels::measure::{MODEL_SHAPES, random_matrix};
use tracing_chrome::ChromeLayerBuilder;
use tracing_subscriber::prelude::*;

const PASSES: usize = 3;

fn main() -> Result<()> {
    if cfg!(debug_assertions) {
        eprintln!("WARNING: debug build; span durations are not representative. Use --release.");
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .context("crate is not inside a workspace")?
        .join("data/kernels");
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let path = dir.join("trace.json");

    // Inputs are allocated up front so the timeline shows only matmul work.
    let mut buffers: Vec<_> = MODEL_SHAPES
        .iter()
        .map(|s| {
            let d = s.dims;
            let a = random_matrix(d.m * d.k, 1);
            let b = random_matrix(d.k * d.n, 2);
            (s, a, b, vec![0.0; d.m * d.n])
        })
        .collect();

    let (chrome, guard) = ChromeLayerBuilder::new()
        .file(&path)
        .include_args(true)
        .build();
    tracing_subscriber::registry().with(chrome).init();

    for pass in 0..PASSES {
        let _forward = tracing::info_span!("forward", pass).entered();
        for (shape, a, b, c) in &mut buffers {
            matmul(a, b, c, shape.dims);
        }
    }

    // The trace file is complete only once the guard has flushed it.
    drop(guard);
    println!("wrote {}", path.display());
    println!("open it at https://ui.perfetto.dev");
    Ok(())
}
