//! Scoreboard: a machine header, the FMA peak sweep and memory bandwidth, then every registered variant on
//! every shape as a markdown table with GFLOP/s, % of peak and the roofline bound, and finally perf-log rows
//! ready to paste into `docs/kernels/perf-log.md`.
//!
//! After the variants come reference rows, marked `(reference)`: `matrixmultiply`'s sgemm
//! everywhere, and Accelerate's `cblas_sgemm` on macOS. They show what tuned code reaches on
//! this machine; the library never calls them. They live in `support/reference.rs`, shared
//! with the criterion bench.
//!
//! Everything printed also goes to `summary.md`, and the raw numbers to `results.json`, in
//! `<output root>/<report id>/` (default root: `data/kernels/reports` in the workspace).
//!
//! ```sh
//! cargo run -p kernels --release --example report -- [--quick] [--peak-only] \
//!     [--variant <name>[,<name>]] [--output-root <dir>]
//! ```

use anyhow::{Context, Result, bail};
#[path = "../support/reference.rs"]
mod reference;

use kernels::matmul::{VARIANTS, Variant};
use kernels::measure::{
    BANDWIDTH_SIZES, FmaPoint, Machine, PERF_LOG_HEADER, SANE_SIMD_PEAK, Shape, TimingConfig,
    bandwidth, best_scalar, best_simd, fma_peak_threads, fma_sweep, gflops, intensity,
    perf_log_row, random_matrix, report_id, report_shapes, roofline, single_thread_peak,
    size_label, time,
};
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use reference::{REFERENCES, check_references};

/// Thread counts in the bandwidth table; the first is the roofline's.
const BANDWIDTH_THREADS: [usize; 2] = [1, 6];

const USAGE: &str = "usage: report [--quick] [--peak-only] [--variant <name>[,<name>]] \
                     [--output-root <dir>]";

struct Args {
    quick: bool,
    peak_only: bool,
    variants: Vec<&'static Variant>,
    output_root: PathBuf,
}

fn parse_args() -> Result<Args> {
    let mut quick = false;
    let mut peak_only = false;
    let mut names: Option<String> = None;
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2);
    let mut output_root = workspace
        .context("crate is not inside a workspace")?
        .join("data/kernels/reports");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--quick" => quick = true,
            "--peak-only" => peak_only = true,
            "--variant" => names = Some(args.next().context("--variant needs a value")?),
            "--output-root" => {
                output_root = args.next().context("--output-root needs a value")?.into();
            }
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
        output_root,
    })
}

/// Prints to stdout and keeps a copy for `summary.md`.
#[derive(Default)]
struct Tee(String);

impl std::fmt::Write for Tee {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        print!("{s}");
        self.0.push_str(s);
        Ok(())
    }
}

fn main() -> Result<()> {
    let args = parse_args()?;
    if !args.peak_only {
        check_references()?;
    }
    let config = if args.quick {
        TimingConfig::quick()
    } else {
        TimingConfig::default()
    };
    let unix_secs = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let machine = Machine::collect();
    let commit = match &machine.commit {
        Some(commit) if machine.dirty => format!("{commit}-dirty"),
        Some(commit) => commit.clone(),
        None => "unknown".into(),
    };
    let id = report_id(unix_secs, &commit);

    let mut out = Tee::default();
    writeln!(out, "{}", machine.header())?;
    if machine.profile == "debug" {
        eprintln!("warning: debug build; timings are meaningless (use --release)");
    }

    let (peak, peaks_json) = peaks(&mut out)?;
    let (dram, bandwidth_json) = bandwidths(&mut out)?;

    let mut results = Vec::new();
    if !args.peak_only {
        writeln!(out, "\n## Results\n")?;
        writeln!(
            out,
            "| variant | shape | m×k×n | median ms | p10 ms | p90 ms | GFLOP/s | % of peak \
             | FLOP/B | roofline GFLOP/s |"
        )?;
        writeln!(out, "|---|---|---|--:|--:|--:|--:|--:|--:|--:|")?;
        let rows = args
            .variants
            .iter()
            .map(|&v| (v, false))
            .chain(REFERENCES.iter().map(|v| (v, true)));
        for (variant, reference) in rows.clone() {
            for shape in report_shapes(variant.max_size, !args.quick) {
                let m = measure(&mut out, variant, reference, shape, config, peak, dram)?;
                results.push(m);
            }
        }
        writeln!(
            out,
            "\nReference rows are not variants and never used by the library. `matrixmultiply` \
             is a tuned pure-Rust BLIS-style sgemm."
        )?;
        #[cfg(target_os = "macos")]
        writeln!(
            out,
            "`accelerate` is Apple's `cblas_sgemm`; it runs on the AMX coprocessor and can \
             exceed the NEON peak (over 100% of peak)."
        )?;

        writeln!(out, "\n## Perf-log rows\n")?;
        writeln!(out, "{PERF_LOG_HEADER}")?;
        for (variant, reference) in rows {
            let gflops: Vec<(&str, f64)> = results
                .iter()
                .filter(|r| r.variant == variant.name)
                .map(|r| (r.shape.name, r.gflops))
                .collect();
            let row = perf_log_row(
                unix_secs,
                &commit,
                &label(variant, reference),
                &gflops,
                peak,
            );
            writeln!(out, "{row}")?;
        }
    }

    let report = json!({
        "id": id,
        "unix_secs": unix_secs,
        "quick": args.quick,
        "machine": machine_json(&machine),
        "peaks": peaks_json,
        "bandwidth": bandwidth_json,
        "results": results.iter().map(Measured::json).collect::<Vec<_>>(),
    });
    let dir = args.output_root.join(&id);
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let write = |name: &str, contents: &str| {
        let path = dir.join(name);
        std::fs::write(&path, contents).with_context(|| format!("writing {}", path.display()))
    };
    write("results.json", &serde_json::to_string_pretty(&report)?)?;
    write("summary.md", &out.0)?;
    println!("\nwrote {}/{{results.json,summary.md}}", dir.display());
    Ok(())
}

fn machine_json(machine: &Machine) -> Value {
    let cpu = &machine.cpu;
    json!({
        "cpu": {
            "name": cpu.name,
            "p_cores": cpu.p_cores,
            "e_cores": cpu.e_cores,
            "l1d_bytes": cpu.l1d_bytes,
            "l2_bytes": cpu.l2_bytes,
        },
        "os": machine.os,
        "os_version": machine.os_version,
        "arch": machine.arch,
        "target_features": machine.target_features,
        "rustc": machine.rustc,
        "profile": machine.profile,
        "commit": machine.commit,
        "dirty": machine.dirty,
    })
}

/// Prints the FMA sweep and thread scaling. Returns the single-thread "% of peak"
/// denominator and the numbers as JSON.
fn peaks(out: &mut Tee) -> Result<(f64, Value)> {
    let sweep = fma_sweep();
    writeln!(out, "## FMA peak, 1 thread\n")?;
    writeln!(out, "| chains | scalar GFLOP/s | SIMD GFLOP/s |")?;
    writeln!(out, "|--:|--:|--:|")?;
    for FmaPoint {
        chains,
        scalar,
        simd,
    } in &sweep
    {
        let simd = simd.map_or("–".into(), |g| format!("{g:.1}"));
        writeln!(out, "| {chains} | {scalar:.1} | {simd} |")?;
    }

    let (scalar_chains, scalar) = best_scalar(&sweep);
    writeln!(
        out,
        "\nscalar peak: {scalar:.1} GFLOP/s at {scalar_chains} chains"
    )?;
    let mut threads_json = Vec::new();
    match best_simd(&sweep) {
        Some((chains, simd)) => {
            writeln!(
                out,
                "SIMD peak: {simd:.1} GFLOP/s at {chains} chains ({:.1}× scalar)",
                simd / scalar
            )?;
            if !SANE_SIMD_PEAK.contains(&simd) {
                eprintln!(
                    "warning: SIMD peak {simd:.1} GFLOP/s is outside {:?}; the probe may be \
                     latency-bound or optimised away",
                    SANE_SIMD_PEAK
                );
            }

            writeln!(out, "\n## SIMD FMA peak by thread count\n")?;
            writeln!(out, "| threads | SIMD GFLOP/s | scaling vs 1 thread |")?;
            writeln!(out, "|--:|--:|--:|")?;
            writeln!(out, "| 1 | {simd:.1} | 1.00× |")?;
            threads_json.push(json!({ "threads": 1, "gflops": simd }));
            for threads in [6, 12] {
                let gflops = fma_peak_threads(threads).expect("SIMD was available in the sweep");
                writeln!(out, "| {threads} | {gflops:.1} | {:.2}× |", gflops / simd)?;
                threads_json.push(json!({ "threads": threads, "gflops": gflops }));
            }
            #[cfg(target_os = "macos")]
            writeln!(
                out,
                "\nmacOS can't pin threads to P-cores; 12 threads mix P- and E-cores (mixed P/E)."
            )?;
        }
        None => writeln!(out, "SIMD peak: no SIMD probe on this architecture")?,
    }
    let peak = single_thread_peak(&sweep);
    writeln!(out, "% of peak uses {peak:.1} GFLOP/s")?;

    let json = json!({
        "sweep": sweep
            .iter()
            .map(|p| json!({ "chains": p.chains, "scalar_gflops": p.scalar, "simd_gflops": p.simd }))
            .collect::<Vec<_>>(),
        "scalar": { "chains": scalar_chains, "gflops": scalar },
        "simd": best_simd(&sweep).map(|(chains, gflops)| json!({ "chains": chains, "gflops": gflops })),
        "simd_threads": threads_json,
        "single_thread_peak_gflops": peak,
    });
    Ok((peak, json))
}

/// Prints read bandwidth by working set and thread count. Returns the single-thread DRAM
/// bandwidth (largest working set) for the roofline, and the numbers as JSON.
fn bandwidths(out: &mut Tee) -> Result<(f64, Value)> {
    writeln!(out, "\n## Read bandwidth\n")?;
    writeln!(out, "| working set | 1 thread GB/s | 6 threads GB/s |")?;
    writeln!(out, "|--:|--:|--:|")?;
    let mut dram = 0.0;
    let mut rows = Vec::new();
    for bytes in BANDWIDTH_SIZES {
        let gbs = BANDWIDTH_THREADS.map(|threads| bandwidth(bytes, threads));
        writeln!(
            out,
            "| {} | {:.1} | {:.1} |",
            size_label(bytes),
            gbs[0],
            gbs[1]
        )?;
        for (threads, gbs) in BANDWIDTH_THREADS.into_iter().zip(gbs) {
            rows.push(json!({ "working_set_bytes": bytes, "threads": threads, "gbs": gbs }));
        }
        dram = gbs[0];
    }
    writeln!(
        out,
        "\nroofline uses {dram:.1} GB/s (1 thread, {}): compulsory traffic from DRAM",
        size_label(BANDWIDTH_SIZES[BANDWIDTH_SIZES.len() - 1])
    )?;
    Ok((dram, json!({ "rows": rows, "roofline_gbs": dram })))
}

/// Row label: the variant name, with ` (reference)` for reference rows.
fn label(variant: &Variant, reference: bool) -> String {
    if reference {
        format!("{} (reference)", variant.name)
    } else {
        variant.name.to_string()
    }
}

/// One variant (or reference) on one shape.
struct Measured {
    variant: &'static str,
    reference: bool,
    shape: Shape,
    median: f64,
    p10: f64,
    p90: f64,
    gflops: f64,
    percent_of_peak: f64,
    intensity: f64,
    roofline: f64,
}

impl Measured {
    fn json(&self) -> Value {
        let d = self.shape.dims;
        json!({
            "variant": self.variant,
            "reference": self.reference,
            "shape": self.shape.name,
            "m": d.m,
            "k": d.k,
            "n": d.n,
            "threads": 1,
            "median_s": self.median,
            "p10_s": self.p10,
            "p90_s": self.p90,
            "gflops": self.gflops,
            "percent_of_peak": self.percent_of_peak,
            "flop_per_byte": self.intensity,
            "roofline_gflops": self.roofline,
        })
    }
}

/// Times one variant on one shape and prints its table row.
fn measure(
    out: &mut Tee,
    variant: &'static Variant,
    reference: bool,
    shape: Shape,
    config: TimingConfig,
    peak: f64,
    dram: f64,
) -> Result<Measured> {
    let d = shape.dims;
    let a = random_matrix(d.m * d.k, 1);
    let b = random_matrix(d.k * d.n, 2);
    let mut c = vec![0.0; d.m * d.n];
    let samples = time(config, || {
        (variant.run)(black_box(&a), black_box(&b), black_box(&mut c), d)
    });
    let median = samples.median();
    let gflops = gflops(d, median);
    let m = Measured {
        variant: variant.name,
        reference,
        shape,
        median,
        p10: samples.percentile(10.0),
        p90: samples.percentile(90.0),
        gflops,
        percent_of_peak: 100.0 * gflops / peak,
        intensity: intensity(d),
        roofline: roofline(d, peak, dram),
    };
    writeln!(
        out,
        "| {} | {} | {}×{}×{} | {:.3} | {:.3} | {:.3} | {:.2} | {:.1} | {:.1} | {:.1} |",
        label(variant, reference),
        shape.name,
        d.m,
        d.k,
        d.n,
        m.median * 1e3,
        m.p10 * 1e3,
        m.p90 * 1e3,
        m.gflops,
        m.percent_of_peak,
        m.intensity,
        m.roofline,
    )?;
    Ok(m)
}
