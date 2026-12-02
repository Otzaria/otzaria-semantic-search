//! Compare the published cleaner with the linear fix, in the same release build.
//! Run `cargo bench --bench daas_clean`; no model or inference backend is needed.
//! This deliberately includes the historical cleaner so the regression remains
//! measurable after upgrading the dependency. Times are machine-specific.
#[path = "support/daas_clean_343bdde.rs"]
mod legacy;
#[path = "../src/semantic/daas_clean.rs"]
mod linear;

use std::hint::black_box;
use std::time::{Duration, Instant};

fn measure(mut clean: impl FnMut(&str) -> String, input: &str, repeats: u32) -> Duration {
    let started = Instant::now();
    for _ in 0..repeats {
        black_box(clean(black_box(input)));
    }
    started.elapsed() / repeats
}

fn compare(label: &str, input: &str, repeats: u32) {
    // Compile both exact cleaner implementations in this crate, so neither pays
    // an extra library/recipe dispatch and both get the same inlining choices.
    assert_eq!(legacy::clean(input), linear::clean(input));
    // Alternate execution order and report the median for inexpensive inputs;
    // a single few-microsecond measurement is dominated by scheduling noise.
    let rounds = if repeats == 1 { 1 } else { 9 };
    let mut old = Vec::new();
    let mut new = Vec::new();
    for round in 0..rounds {
        if round % 2 == 0 {
            old.push(measure(legacy::clean, input, repeats));
            new.push(measure(linear::clean, input, repeats));
        } else {
            new.push(measure(linear::clean, input, repeats));
            old.push(measure(legacy::clean, input, repeats));
        }
    }
    old.sort_unstable();
    new.sort_unstable();
    let (old, new) = (old[rounds / 2], new[rounds / 2]);
    println!(
        "{label},{},{:.6},{:.6},{:.2}",
        input.len(),
        old.as_secs_f64() * 1000.0,
        new.as_secs_f64() * 1000.0,
        old.as_secs_f64() / new.as_secs_f64()
    );
}

fn main() {
    if cfg!(debug_assertions) {
        eprintln!("Run cargo bench --bench daas_clean for release measurements");
        return;
    }
    println!("case,bytes,legacy_ms,linear_ms,speedup");
    if !std::env::args().any(|arg| arg == "--ordinary-only") {
        for length in [10_000, 40_000, 160_000, 640_000] {
            compare("unclosed", &"<".repeat(length), 1);
        }
    }
    // Preserve ordinary passage/query cost as well as the adversarial slope.
    compare(
        "normal",
        &"הלכה <b>למעשה</b> ש״ס ר׳ אָב־גּד ".repeat(12),
        2_000,
    );
    compare("empty_tags", &"a<>ב ".repeat(100_000), 5);
}
