//! The chart analyzer and the foot simulation, on their own, with no machine learning: read a
//! simfile (`sim_loader`), analyze a chart and foot it (`chart_analyzer`), and print it all as JSON
//! (`analysis`). `ddr-trainer` builds its rating model on this, and `ddr-footing` is the
//! command-line tool for other programs.

pub mod analysis;
pub mod chart_analyzer;
pub mod sim_loader;

/// The source files that decide a chart's statistics, with their paths from the old `src/`, so
/// `ddr-trainer`'s cached statistics keep their fingerprints.
pub const SOURCES: [(&str, &str); 11] = [
    ("sim_loader.rs", include_str!("sim_loader.rs")),
    ("chart_analyzer.rs", include_str!("chart_analyzer.rs")),
    (
        "chart_analyzer/counts.rs",
        include_str!("chart_analyzer/counts.rs"),
    ),
    (
        "chart_analyzer/compression.rs",
        include_str!("chart_analyzer/compression.rs"),
    ),
    (
        "chart_analyzer/radar.rs",
        include_str!("chart_analyzer/radar.rs"),
    ),
    (
        "chart_analyzer/technique.rs",
        include_str!("chart_analyzer/technique.rs"),
    ),
    (
        "chart_analyzer/sequences.rs",
        include_str!("chart_analyzer/sequences.rs"),
    ),
    (
        "chart_analyzer/statistics.rs",
        include_str!("chart_analyzer/statistics.rs"),
    ),
    (
        "chart_analyzer/footing.rs",
        include_str!("chart_analyzer/footing.rs"),
    ),
    (
        "chart_analyzer/footing/patterns.rs",
        include_str!("chart_analyzer/footing/patterns.rs"),
    ),
    (
        "chart_analyzer/footing/moves.rs",
        include_str!("chart_analyzer/footing/moves.rs"),
    ),
];

const FNV_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

/// 64-bit FNV-1a, continuing from `hash`. These hashes are saved, and std's hasher can change
/// between Rust releases.
pub fn fnv1a(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// A hash of `SOURCES`, carried on from `hash`.
pub fn fingerprint_from(hash: u64) -> u64 {
    SOURCES.iter().fold(hash, |hash, (path, source)| {
        fnv1a(fnv1a(hash, path.as_bytes()), source.as_bytes())
    })
}

/// A hash of `SOURCES`: the same analyzer source gives the same statistics.
pub fn fingerprint() -> u64 {
    fingerprint_from(FNV_OFFSET_BASIS)
}
