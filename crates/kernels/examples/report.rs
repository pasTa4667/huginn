//! Scoreboard: the FMA peak sweep and memory bandwidth, then every registered variant on
//! every shape as a markdown table with GFLOP/s, % of peak and the roofline bound.
//!
//! ```sh
//! cargo run -p kernels --release --example report -- [--quick] [--peak-only] [--variant <name>[,<name>]]
//! ```

use anyhow::{Context, Result, bail};
use kernels::matmul::{VARIANTS, Variant};
use kernels::measure::{
    BANDWIDTH_SIZES, FmaPoint, SANE_SIMD_PEAK, Shape, TimingConfig, bandwidth, best_scalar,
    best_simd, fma_peak_threads, fma_sweep, gflops, intensity, random_matrix, report_shapes,
    roofline, single_thread_peak, time,
};
use std::hint::black_box;

/// Thread counts in the bandwidth table; the first is the roofline's.
const BANDWIDTH_THREADS: [usize; 2] = [1, 6];

const USAGE: &str = "usage: report [--quick] [--peak-only] [--variant <name>[,<name>]]";

struct Args {
    quick: bool,
    peak_only: bool,
    variants: Vec<&'static Variant>,
}

fn parse_args() -> Result<Args> {
    let mut quick = false;
    let mut peak_only = false;
    let mut names: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--quick" => quick = true,
            "--peak-only" => peak_only = true,
            "--variant" => names = Some(args.next().context("--variant needs a value")?),
            other => bail!("unknown argument {other:?}; {USAGE}"),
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
    Ok(Args {
        quick,
        peak_only,
        variants,
    })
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

    let peak = peaks();
    let dram = bandwidths();
    if args.peak_only {
        return Ok(());
    }

    println!("\n## Results\n");
    println!(
        "| variant | shape | m×k×n | median ms | p10 ms | p90 ms | GFLOP/s | % of peak \
         | FLOP/B | roofline GFLOP/s |"
    );
    println!("|---|---|---|--:|--:|--:|--:|--:|--:|--:|");
    for variant in &args.variants {
        for shape in report_shapes(variant.max_size, !args.quick) {
            row(variant, shape, config, peak, dram);
        }
    }
    Ok(())
}

/// Prints the FMA sweep and thread scaling; returns the single-thread "% of peak" denominator.
fn peaks() -> f64 {
    let sweep = fma_sweep();
    println!("## FMA peak, 1 thread\n");
    println!("| chains | scalar GFLOP/s | SIMD GFLOP/s |");
    println!("|--:|--:|--:|");
    for FmaPoint {
        chains,
        scalar,
        simd,
    } in &sweep
    {
        let simd = simd.map_or("–".into(), |g| format!("{g:.1}"));
        println!("| {chains} | {scalar:.1} | {simd} |");
    }

    let (scalar_chains, scalar) = best_scalar(&sweep);
    println!("\nscalar peak: {scalar:.1} GFLOP/s at {scalar_chains} chains");
    match best_simd(&sweep) {
        Some((chains, simd)) => {
            println!(
                "SIMD peak: {simd:.1} GFLOP/s at {chains} chains ({:.1}× scalar)",
                simd / scalar
            );
            if !SANE_SIMD_PEAK.contains(&simd) {
                eprintln!(
                    "warning: SIMD peak {simd:.1} GFLOP/s is outside {:?}; the probe may be \
                     latency-bound or optimised away",
                    SANE_SIMD_PEAK
                );
            }

            println!("\n## SIMD FMA peak by thread count\n");
            println!("| threads | SIMD GFLOP/s | scaling vs 1 thread |");
            println!("|--:|--:|--:|");
            println!("| 1 | {simd:.1} | 1.00× |");
            for threads in [6, 12] {
                let gflops = fma_peak_threads(threads).expect("SIMD was available in the sweep");
                println!("| {threads} | {gflops:.1} | {:.2}× |", gflops / simd);
            }
            #[cfg(target_os = "macos")]
            println!(
                "\nmacOS can't pin threads to P-cores; 12 threads mix P- and E-cores (mixed P/E)."
            );
        }
        None => println!("SIMD peak: no SIMD probe on this architecture"),
    }
    let peak = single_thread_peak(&sweep);
    println!("% of peak uses {peak:.1} GFLOP/s");
    peak
}

/// Prints read bandwidth by working set and thread count; returns the single-thread DRAM
/// bandwidth (largest working set) for the roofline.
fn bandwidths() -> f64 {
    println!("\n## Read bandwidth\n");
    println!("| working set | 1 thread GB/s | 6 threads GB/s |");
    println!("|--:|--:|--:|");
    let mut dram = 0.0;
    for bytes in BANDWIDTH_SIZES {
        let gbs = BANDWIDTH_THREADS.map(|threads| bandwidth(bytes, threads));
        println!("| {} | {:.1} | {:.1} |", size_label(bytes), gbs[0], gbs[1]);
        dram = gbs[0];
    }
    println!(
        "\nroofline uses {dram:.1} GB/s (1 thread, {}): compulsory traffic from DRAM",
        size_label(BANDWIDTH_SIZES[BANDWIDTH_SIZES.len() - 1])
    );
    dram
}

fn size_label(bytes: usize) -> String {
    if bytes >= 1 << 20 {
        format!("{} MiB", bytes >> 20)
    } else {
        format!("{} KiB", bytes >> 10)
    }
}

/// Times one variant on one shape and prints its table row.
fn row(variant: &Variant, shape: Shape, config: TimingConfig, peak: f64, dram: f64) {
    let d = shape.dims;
    let a = random_matrix(d.m * d.k, 1);
    let b = random_matrix(d.k * d.n, 2);
    let mut c = vec![0.0; d.m * d.n];
    let samples = time(config, || {
        (variant.run)(black_box(&a), black_box(&b), black_box(&mut c), d)
    });
    let median = samples.median();
    let gflops = gflops(d, median);
    println!(
        "| {} | {} | {}×{}×{} | {:.3} | {:.3} | {:.3} | {:.2} | {:.1} | {:.1} | {:.1} |",
        variant.name,
        shape.name,
        d.m,
        d.k,
        d.n,
        median * 1e3,
        samples.percentile(10.0) * 1e3,
        samples.percentile(90.0) * 1e3,
        gflops,
        100.0 * gflops / peak,
        intensity(d),
        roofline(d, peak, dram),
    );
}
