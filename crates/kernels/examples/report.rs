//! Scoreboard: every registered variant on every shape, as a markdown GFLOP/s table.
//!
//! ```sh
//! cargo run -p kernels --release --example report -- [--quick] [--variant <name>[,<name>]]
//! ```

use anyhow::{Context, Result, bail};
use kernels::matmul::{VARIANTS, Variant};
use kernels::measure::{Shape, TimingConfig, gflops, random_matrix, report_shapes, time};
use std::hint::black_box;

struct Args {
    quick: bool,
    variants: Vec<&'static Variant>,
}

fn parse_args() -> Result<Args> {
    let mut quick = false;
    let mut names: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--quick" => quick = true,
            "--variant" => names = Some(args.next().context("--variant needs a value")?),
            other => bail!(
                "unknown argument {other:?}; usage: report [--quick] [--variant <name>[,<name>]]"
            ),
        }
    }
    let variants = match names {
        None => VARIANTS.iter().collect(),
        Some(names) => names
            .split(',')
            .map(|name| {
                VARIANTS.iter().find(|v| v.name == name).with_context(|| {
                    let available: Vec<_> = VARIANTS.iter().map(|v| v.name).collect();
                    format!(
                        "unknown variant {name:?}; available: {}",
                        available.join(", ")
                    )
                })
            })
            .collect::<Result<_>>()?,
    };
    Ok(Args { quick, variants })
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let config = if args.quick {
        TimingConfig::quick()
    } else {
        TimingConfig::default()
    };
    if cfg!(debug_assertions) {
        eprintln!("warning: debug build; timings are meaningless (use --release)");
    }

    println!("| variant | shape | m×k×n | median ms | p10 ms | p90 ms | GFLOP/s |");
    println!("|---|---|---|--:|--:|--:|--:|");
    for variant in &args.variants {
        for shape in report_shapes(variant.max_size, !args.quick) {
            row(variant, shape, config);
        }
    }
    Ok(())
}

/// Times one variant on one shape and prints its table row.
fn row(variant: &Variant, shape: Shape, config: TimingConfig) {
    let d = shape.dims;
    let a = random_matrix(d.m * d.k, 1);
    let b = random_matrix(d.k * d.n, 2);
    let mut c = vec![0.0; d.m * d.n];
    let samples = time(config, || {
        (variant.run)(black_box(&a), black_box(&b), black_box(&mut c), d)
    });
    let median = samples.median();
    println!(
        "| {} | {} | {}×{}×{} | {:.3} | {:.3} | {:.3} | {:.2} |",
        variant.name,
        shape.name,
        d.m,
        d.k,
        d.n,
        median * 1e3,
        samples.percentile(10.0) * 1e3,
        samples.percentile(90.0) * 1e3,
        gflops(d, median),
    );
}
