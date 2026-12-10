//! What the numbers were measured on: CPU, caches, OS, compiler, build profile and commit.
//!
//! Best effort throughout: anything that can't be found is `None` or `"unknown"`, never
//! an error. This is the only part of the library that does I/O (`sysctl`, `rustc`, `git`
//! and `/proc/cpuinfo`).

use std::collections::HashMap;

/// CPU model, core counts and cache sizes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cpu {
    pub name: Option<String>,
    /// Performance cores; every core on machines without a P/E split.
    pub p_cores: Option<usize>,
    /// Efficiency cores; `None` on machines without a P/E split.
    pub e_cores: Option<usize>,
    /// L1 data cache per P-core, in bytes.
    pub l1d_bytes: Option<usize>,
    /// L2 cache of a P-core cluster, in bytes.
    pub l2_bytes: Option<usize>,
}

/// Everything the report header says about where it ran.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Machine {
    pub cpu: Cpu,
    /// `std::env::consts::OS`, e.g. `macos`.
    pub os: &'static str,
    pub os_version: Option<String>,
    /// `std::env::consts::ARCH`, e.g. `aarch64`.
    pub arch: &'static str,
    /// SIMD-relevant target features enabled at compile time.
    pub target_features: Vec<&'static str>,
    /// `rustc -V` output.
    pub rustc: Option<String>,
    /// `debug` or `release`, from `debug_assertions` (`profiling` reports as `release`).
    pub profile: &'static str,
    /// Short git commit of the working tree.
    pub commit: Option<String>,
    /// Uncommitted changes, including untracked files, at report time.
    pub dirty: bool,
}

const UNKNOWN: &str = "unknown";

/// `sysctl` keys read on macOS. Unknown oids are skipped by `sysctl` itself.
const SYSCTL_KEYS: &[&str] = &[
    "machdep.cpu.brand_string",
    "hw.perflevel0.physicalcpu",
    "hw.perflevel1.physicalcpu",
    "hw.perflevel0.l1dcachesize",
    "hw.perflevel0.l2cachesize",
    "hw.physicalcpu",
    "hw.l1dcachesize",
    "hw.l2cachesize",
    "kern.osproductversion",
];

impl Machine {
    /// Collects machine info. Takes a few tens of milliseconds (it runs `sysctl`, `rustc`
    /// and `git`) and never fails.
    pub fn collect() -> Self {
        let (cpu, os_version) = if cfg!(target_os = "macos") {
            let text = stdout("sysctl", SYSCTL_KEYS).unwrap_or_default();
            let version = key_values(&text)
                .get("kern.osproductversion")
                .map(|v| v.to_string());
            (cpu_from_sysctl(&text), version)
        } else {
            let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
            let version = std::fs::read_to_string("/proc/sys/kernel/osrelease")
                .ok()
                .map(|v| v.trim().to_owned());
            (cpu_from_cpuinfo(&cpuinfo), version)
        };
        let commit = stdout("git", &["rev-parse", "--short", "HEAD"]);
        let dirty = commit.is_some() && stdout("git", &["status", "--porcelain"]).is_some();
        Self {
            cpu,
            os: std::env::consts::OS,
            os_version,
            arch: std::env::consts::ARCH,
            target_features: target_features(),
            rustc: stdout("rustc", &["-V"]),
            profile: if cfg!(debug_assertions) {
                "debug"
            } else {
                "release"
            },
            commit,
            dirty,
        }
    }

    /// The report header as markdown. Debug builds get a loud warning.
    pub fn header(&self) -> String {
        let cpu = &self.cpu;
        let cores = match (cpu.p_cores, cpu.e_cores) {
            (Some(p), Some(e)) => format!("{p} P + {e} E cores"),
            (Some(p), None) => format!("{p} cores"),
            (None, _) => format!("{UNKNOWN} cores"),
        };
        let size = |bytes: Option<usize>| bytes.map_or(UNKNOWN.into(), size_label);
        let features = if self.target_features.is_empty() {
            "none".into()
        } else {
            self.target_features.join(", ")
        };
        let mut out = format!(
            "# kernels report\n\n\
             - CPU: {}, {cores}, {} L1d, {} L2\n\
             - OS: {} {}, {}\n\
             - target features: {features}\n\
             - rustc: {}\n\
             - profile: {}\n\
             - commit: {}{}\n",
            cpu.name.as_deref().unwrap_or(UNKNOWN),
            size(cpu.l1d_bytes),
            size(cpu.l2_bytes),
            self.os,
            self.os_version.as_deref().unwrap_or(UNKNOWN),
            self.arch,
            self.rustc.as_deref().unwrap_or(UNKNOWN),
            self.profile,
            self.commit.as_deref().unwrap_or(UNKNOWN),
            if self.dirty { " (dirty)" } else { "" },
        );
        if self.profile == "debug" {
            out.push_str(
                "\n> **WARNING: debug build. These timings are meaningless; rerun with \
                 `--release`.**\n",
            );
        }
        out
    }
}

/// Trimmed stdout of a command run in this crate's directory, or `None` if it couldn't
/// start or printed nothing. A non-zero exit still counts: `sysctl` exits 1 when one of
/// several keys is unknown but prints the others.
fn stdout(program: &str, args: &[&str]) -> Option<String> {
    let output = std::process::Command::new(program)
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    (!text.is_empty()).then_some(text)
}

/// SIMD-relevant target features this build was compiled with.
fn target_features() -> Vec<&'static str> {
    let mut features = Vec::new();
    macro_rules! check {
        ($($name:tt),*) => {
            $(if cfg!(target_feature = $name) {
                features.push($name);
            })*
        };
    }
    #[cfg(target_arch = "aarch64")]
    check!("neon", "fp16", "dotprod", "i8mm", "bf16", "sve");
    #[cfg(target_arch = "x86_64")]
    check!("sse2", "sse4.2", "avx", "avx2", "fma", "avx512f");
    features
}

/// `key: value` lines (as printed by `sysctl` and `/proc/cpuinfo`), split at the first
/// colon and trimmed. Lines without a colon are skipped; later duplicates win.
pub fn key_values(text: &str) -> HashMap<&str, &str> {
    text.lines()
        .filter_map(|line| line.split_once(':'))
        .map(|(key, value)| (key.trim(), value.trim()))
        .collect()
}

/// CPU info from `sysctl` output on macOS. Apple silicon reports P-cores as `perflevel0`
/// and E-cores as `perflevel1`. Without perf levels, the plain `hw.*` keys are used.
pub fn cpu_from_sysctl(text: &str) -> Cpu {
    let kv = key_values(text);
    let number = |key: &str| kv.get(key).and_then(|v| v.parse().ok());
    let first = |keys: [&str; 2]| keys.into_iter().find_map(number);
    Cpu {
        name: kv.get("machdep.cpu.brand_string").map(|v| v.to_string()),
        p_cores: first(["hw.perflevel0.physicalcpu", "hw.physicalcpu"]),
        e_cores: number("hw.perflevel1.physicalcpu"),
        l1d_bytes: first(["hw.perflevel0.l1dcachesize", "hw.l1dcachesize"]),
        l2_bytes: first(["hw.perflevel0.l2cachesize", "hw.l2cachesize"]),
    }
}

/// CPU info from `/proc/cpuinfo` on Linux: model name and logical CPU count. Caches stay
/// unknown.
pub fn cpu_from_cpuinfo(text: &str) -> Cpu {
    let kv = key_values(text);
    let processors = text
        .lines()
        .filter(|line| line.split(':').next().map(str::trim) == Some("processor"))
        .count();
    Cpu {
        name: ["model name", "Model"]
            .into_iter()
            .find_map(|key| kv.get(key).map(|v| v.to_string())),
        p_cores: (processors > 0).then_some(processors),
        ..Cpu::default()
    }
}

/// `64 KiB`, `16 MiB`: the largest binary unit that divides `bytes` exactly.
pub fn size_label(bytes: usize) -> String {
    let (shift, unit) = [(30, "GiB"), (20, "MiB"), (10, "KiB")]
        .into_iter()
        .find(|&(shift, _)| bytes != 0 && bytes.is_multiple_of(1 << shift))
        .unwrap_or((0, "B"));
    format!("{} {unit}", bytes >> shift)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `sysctl` output captured on the dev machine (Apple M3 Pro). The plain `hw.l1d…` and
    /// `hw.l2…` keys describe the E-cores; the P-core values are under `perflevel0`.
    const M3_PRO: &str = "\
machdep.cpu.brand_string: Apple M3 Pro
hw.perflevel0.physicalcpu: 6
hw.perflevel1.physicalcpu: 6
hw.perflevel0.l1dcachesize: 131072
hw.perflevel0.l2cachesize: 16777216
hw.physicalcpu: 12
hw.l1dcachesize: 65536
hw.l2cachesize: 4194304
kern.osproductversion: 27.2.1
";

    /// No `perflevel` keys, as on an Intel Mac.
    const INTEL_MAC: &str = "\
machdep.cpu.brand_string: Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz
hw.physicalcpu: 6
hw.l1dcachesize: 32768
hw.l2cachesize: 262144
";

    const CPUINFO_X86: &str = "\
processor\t: 0
vendor_id\t: GenuineIntel
model name\t: Intel(R) Xeon(R) CPU @ 2.20GHz
flags\t\t: fpu vme de pse

processor\t: 1
vendor_id\t: GenuineIntel
model name\t: Intel(R) Xeon(R) CPU @ 2.20GHz
flags\t\t: fpu vme de pse
";

    #[test]
    fn key_values_split_at_the_first_colon_and_trim() {
        let kv = key_values("a.b: x: y\nmodel name\t: M3\n\nno colon here\n");
        assert_eq!(kv.get("a.b"), Some(&"x: y"));
        assert_eq!(kv.get("model name"), Some(&"M3"));
        assert_eq!(kv.len(), 2);
    }

    #[test]
    fn sysctl_on_apple_silicon_uses_p_core_caches() {
        assert_eq!(
            cpu_from_sysctl(M3_PRO),
            Cpu {
                name: Some("Apple M3 Pro".into()),
                p_cores: Some(6),
                e_cores: Some(6),
                l1d_bytes: Some(128 << 10),
                l2_bytes: Some(16 << 20),
            }
        );
    }

    #[test]
    fn sysctl_without_perf_levels_falls_back_to_plain_keys() {
        assert_eq!(
            cpu_from_sysctl(INTEL_MAC),
            Cpu {
                name: Some("Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz".into()),
                p_cores: Some(6),
                e_cores: None,
                l1d_bytes: Some(32 << 10),
                l2_bytes: Some(256 << 10),
            }
        );
    }

    #[test]
    fn missing_or_garbled_sysctl_values_are_unknown() {
        assert_eq!(cpu_from_sysctl(""), Cpu::default());
        assert_eq!(cpu_from_sysctl("hw.physicalcpu: lots\n").p_cores, None);
    }

    #[test]
    fn cpuinfo_gives_model_name_and_processor_count() {
        assert_eq!(
            cpu_from_cpuinfo(CPUINFO_X86),
            Cpu {
                name: Some("Intel(R) Xeon(R) CPU @ 2.20GHz".into()),
                p_cores: Some(2),
                ..Cpu::default()
            }
        );
        assert_eq!(cpu_from_cpuinfo(""), Cpu::default());
    }

    fn dev_machine(profile: &'static str) -> Machine {
        Machine {
            cpu: cpu_from_sysctl(M3_PRO),
            os: "macos",
            os_version: Some("27.2.1".into()),
            arch: "aarch64",
            target_features: vec!["neon", "fp16"],
            rustc: Some("rustc 1.97.1 (8bab26f4f 2026-07-14)".into()),
            profile,
            commit: Some("0c9f1f3".into()),
            dirty: true,
        }
    }

    #[test]
    fn header_describes_the_machine() {
        assert_eq!(
            dev_machine("release").header(),
            "# kernels report\n\n\
             - CPU: Apple M3 Pro, 6 P + 6 E cores, 128 KiB L1d, 16 MiB L2\n\
             - OS: macos 27.2.1, aarch64\n\
             - target features: neon, fp16\n\
             - rustc: rustc 1.97.1 (8bab26f4f 2026-07-14)\n\
             - profile: release\n\
             - commit: 0c9f1f3 (dirty)\n"
        );
    }

    #[test]
    fn header_warns_in_debug_builds_only() {
        assert!(
            dev_machine("debug")
                .header()
                .contains("WARNING: debug build")
        );
        assert!(!dev_machine("release").header().contains("WARNING"));
    }

    #[test]
    fn header_says_unknown_for_missing_info() {
        let machine = Machine {
            cpu: Cpu::default(),
            os_version: None,
            target_features: vec![],
            rustc: None,
            commit: None,
            dirty: false,
            ..dev_machine("release")
        };
        let header = machine.header();
        assert!(header.contains("- CPU: unknown, unknown cores, unknown L1d, unknown L2\n"));
        assert!(header.contains("- OS: macos unknown, aarch64\n"));
        assert!(header.contains("- target features: none\n"));
        assert!(header.contains("- rustc: unknown\n"));
        assert!(header.contains("- commit: unknown\n"));
    }

    #[test]
    fn collect_never_fails_and_finds_this_build() {
        let machine = Machine::collect();
        assert_eq!(machine.arch, std::env::consts::ARCH);
        assert_eq!(machine.profile == "debug", cfg!(debug_assertions));
        assert!(machine.rustc.is_some_and(|v| v.starts_with("rustc ")));
    }

    #[test]
    fn size_labels_use_binary_units() {
        assert_eq!(size_label(64 << 10), "64 KiB");
        assert_eq!(size_label(16 << 20), "16 MiB");
        assert_eq!(size_label(512 << 20), "512 MiB");
        assert_eq!(size_label(2 << 30), "2 GiB");
        assert_eq!(size_label(1000), "1000 B");
        assert_eq!(size_label(1536 << 10), "1536 KiB");
        assert_eq!(size_label(0), "0 B");
    }
}
