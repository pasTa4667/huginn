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
//! Variants marked `threaded` run once per `--threads` count (default 1, 2, 4, 6, 12), each
//! in its own `rayon::ThreadPool`, with a speedup over their 1-thread result. Every other
//! variant and the references run once, single-threaded. % of peak compares a row with the
//! SIMD FMA peak at its own thread count.
//!
//! ```sh
//! cargo run -p kernels --release --example report -- [--quick] [--peak-only] \
//!     [--variant <name>[,<name>]] [--threads <n>[,<n>]] [--output-root <dir>]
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
use rayon::ThreadPoolBuilder;
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use reference::{REFERENCES, check_references};

/// Thread counts in the bandwidth table; the first is the roofline's.
const BANDWIDTH_THREADS: [usize; 2] = [1, 6];

/// Thread counts for threaded variants unless `--threads` is given.
const DEFAULT_THREADS: [usize; 5] = [1, 2, 4, 6, 12];

/// Thread counts the FMA peak table always shows, whatever `--threads` says.
const PEAK_THREADS: [usize; 2] = [6, 12];

const USAGE: &str = "usage: report [--quick] [--peak-only] [--variant <name>[,<name>]] \
                     [--threads <n>[,<n>]] [--output-root <dir>]";

struct Args {
    quick: bool,
    peak_only: bool,
    variants: Vec<&'static Variant>,
    /// Ascending, without duplicates, all positive.
    threads: Vec<usize>,
    output_root: PathBuf,
}

/// Parses `--threads 1,6,12`: positive counts, returned sorted and deduplicated.
fn parse_threads(list: &str) -> Result<Vec<usize>> {
    let mut threads = list
        .split(',')
        .map(|t| match t.trim().parse::<usize>() {
            Ok(n) if n > 0 => Ok(n),
            _ => bail!("--threads needs positive integers, got {t:?}"),
        })
        .collect::<Result<Vec<_>>>()?;
    threads.sort_unstable();
    threads.dedup();
    Ok(threads)
}

fn parse_args() -> Result<Args> {
    let mut quick = false;
    let mut peak_only = false;
    let mut names: Option<String> = None;
    let mut threads = DEFAULT_THREADS.to_vec();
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
            "--threads" => {
                threads = parse_threads(&args.next().context("--threads needs a value")?)?;
            }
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
        threads,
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

    let peak_threads: Vec<usize> = {
        let mut counts: Vec<usize> = args.threads.iter().chain(&PEAK_THREADS).copied().collect();
        counts.sort_unstable();
        counts.dedup();
        counts
    };
    let (peaks, peaks_json) = peaks(&mut out, &peak_threads)?;
    let (dram, bandwidth_json) = bandwidths(&mut out)?;

    let mut results = Vec::new();
    if !args.peak_only {
        writeln!(out, "\n## Results\n")?;
        writeln!(
            out,
            "| variant | threads | shape | m×k×n | median ms | p10 ms | p90 ms | GFLOP/s \
             | % of peak | FLOP/B | roofline GFLOP/s | speedup |"
        )?;
        writeln!(out, "|---|--:|---|---|--:|--:|--:|--:|--:|--:|--:|--:|")?;
        // Threaded variants once per thread count, everything else once at 1 thread.
        let rows: Vec<Row> = args
            .variants
            .iter()
            .map(|&v| (v, false))
            .chain(REFERENCES.iter().map(|v| (v, true)))
            .flat_map(|(variant, reference)| {
                let counts = if variant.threaded {
                    args.threads.clone()
                } else {
                    vec![1]
                };
                counts.into_iter().map(move |threads| Row {
                    variant,
                    reference,
                    threads,
                })
            })
            .collect();
        for &row in &rows {
            let pool = ThreadPoolBuilder::new().num_threads(row.threads).build()?;
            for shape in report_shapes(row.variant.max_size, !args.quick) {
                // Threaded rows compare with their own 1-thread result, measured first.
                let base = results
                    .iter()
                    .find(|r: &&Measured| r.row.threads == 1 && r.row.same(row) && r.shape == shape)
                    .filter(|_| row.variant.threaded)
                    .map(|r| r.median);
                let peak = peak_at(&peaks, row.threads);
                let m = pool.install(|| measure(&mut out, row, shape, config, peak, dram, base))?;
                results.push(m);
            }
        }
        writeln!(
            out,
            "\n% of peak and the roofline use the SIMD FMA peak at the row's thread count; the \
             roofline uses 1-thread DRAM bandwidth. `speedup` is over the same variant at 1 thread."
        )?;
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
        for row in rows {
            let gflops: Vec<(&str, f64)> = results
                .iter()
                .filter(|r| r.row.same(row) && r.row.threads == row.threads)
                .map(|r| (r.shape.name, r.gflops))
                .collect();
            let peak = peak_at(&peaks, row.threads);
            let line = perf_log_row(unix_secs, &commit, &row.log_label(), &gflops, peak);
            writeln!(out, "{line}")?;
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

/// The "% of peak" denominator for `threads`: the measured SIMD peak at that count. Off
/// aarch64 there is no multi-thread probe, so the 1-thread peak is scaled linearly.
fn peak_at(peaks: &[(usize, f64)], threads: usize) -> f64 {
    peaks
        .iter()
        .find(|&&(t, _)| t == threads)
        .map_or(peaks[0].1 * threads as f64, |&(_, gflops)| gflops)
}

/// Prints the FMA sweep and the SIMD peak at each of `thread_counts`. Returns
/// `(threads, GFLOP/s)` pairs, starting with the single-thread peak, and the numbers as JSON.
fn peaks(out: &mut Tee, thread_counts: &[usize]) -> Result<(Vec<(usize, f64)>, Value)> {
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
    let mut peaks = vec![(1, single_thread_peak(&sweep))];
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
            for &threads in thread_counts.iter().filter(|&&t| t > 1) {
                let gflops = fma_peak_threads(threads).expect("SIMD was available in the sweep");
                writeln!(out, "| {threads} | {gflops:.1} | {:.2}× |", gflops / simd)?;
                threads_json.push(json!({ "threads": threads, "gflops": gflops }));
                peaks.push((threads, gflops));
            }
            #[cfg(target_os = "macos")]
            writeln!(
                out,
                "\nmacOS can't pin threads to P-cores; 12 threads mix P- and E-cores (mixed P/E)."
            )?;
        }
        None => writeln!(out, "SIMD peak: no SIMD probe on this architecture")?,
    }
    writeln!(out, "% of peak at 1 thread uses {:.1} GFLOP/s", peaks[0].1)?;

    let json = json!({
        "sweep": sweep
            .iter()
            .map(|p| json!({ "chains": p.chains, "scalar_gflops": p.scalar, "simd_gflops": p.simd }))
            .collect::<Vec<_>>(),
        "scalar": { "chains": scalar_chains, "gflops": scalar },
        "simd": best_simd(&sweep).map(|(chains, gflops)| json!({ "chains": chains, "gflops": gflops })),
        "simd_threads": threads_json,
        "single_thread_peak_gflops": peaks[0].1,
    });
    Ok((peaks, json))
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

/// One line of the results: a variant (or reference) at one thread count.
#[derive(Clone, Copy)]
struct Row {
    variant: &'static Variant,
    reference: bool,
    threads: usize,
}

impl Row {
    /// Same variant or reference, at any thread count.
    fn same(self, other: Row) -> bool {
        self.variant.name == other.variant.name && self.reference == other.reference
    }

    /// The variant name, with ` (reference)` for reference rows.
    fn label(self) -> String {
        if self.reference {
            format!("{} (reference)", self.variant.name)
        } else {
            self.variant.name.to_string()
        }
    }

    /// The perf-log label: [`Row::label`], plus ` ×N` threads for threaded variants.
    fn log_label(self) -> String {
        if self.variant.threaded {
            format!("{} ×{}", self.label(), self.threads)
        } else {
            self.label()
        }
    }
}

/// One row on one shape.
struct Measured {
    row: Row,
    shape: Shape,
    median: f64,
    p10: f64,
    p90: f64,
    gflops: f64,
    percent_of_peak: f64,
    intensity: f64,
    roofline: f64,
    /// 1-thread median / this median; threaded variants only.
    speedup: Option<f64>,
}

impl Measured {
    fn json(&self) -> Value {
        let d = self.shape.dims;
        json!({
            "variant": self.row.variant.name,
            "reference": self.row.reference,
            "threaded": self.row.variant.threaded,
            "shape": self.shape.name,
            "m": d.m,
            "k": d.k,
            "n": d.n,
            "threads": self.row.threads,
            "median_s": self.median,
            "p10_s": self.p10,
            "p90_s": self.p90,
            "gflops": self.gflops,
            "percent_of_peak": self.percent_of_peak,
            "flop_per_byte": self.intensity,
            "roofline_gflops": self.roofline,
            "speedup": self.speedup,
        })
    }
}

/// Times one row on one shape in the current rayon pool and prints its table line.
/// `base` is the 1-thread median for the speedup column.
fn measure(
    out: &mut Tee,
    row: Row,
    shape: Shape,
    config: TimingConfig,
    peak: f64,
    dram: f64,
    base: Option<f64>,
) -> Result<Measured> {
    let d = shape.dims;
    let a = random_matrix(d.m * d.k, 1);
    let b = random_matrix(d.k * d.n, 2);
    let mut c = vec![0.0; d.m * d.n];
    let samples = time(config, || {
        (row.variant.run)(black_box(&a), black_box(&b), black_box(&mut c), d)
    });
    let median = samples.median();
    let gflops = gflops(d, median);
    let m = Measured {
        row,
        shape,
        median,
        p10: samples.percentile(10.0),
        p90: samples.percentile(90.0),
        gflops,
        percent_of_peak: 100.0 * gflops / peak,
        intensity: intensity(d),
        roofline: roofline(d, peak, dram),
        speedup: base.map(|base| base / median),
    };
    writeln!(
        out,
        "| {} | {} | {} | {}×{}×{} | {:.3} | {:.3} | {:.3} | {:.2} | {:.1} | {:.1} | {:.1} | {} |",
        row.label(),
        row.threads,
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
        m.speedup.map_or("–".into(), |s| format!("{s:.2}×")),
    )?;
    Ok(m)
}
