//! Links the static FAISS that `tools/faiss/build_faiss.sh` installs, for feature
//! `faiss-ivf` only. Without the feature this does nothing, so a default build links
//! exactly what it did before.

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var_os("CARGO_FEATURE_FAISS_IVF").is_none() {
        return;
    }
    println!("cargo:rerun-if-env-changed=OTZARIA_FAISS_DIR");
    println!("cargo:rerun-if-env-changed=OTZARIA_FAISS_OPENMP");

    let prefix = match env::var_os("OTZARIA_FAISS_DIR") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => panic!(
            "feature `faiss-ivf` links a prebuilt static FAISS: set OTZARIA_FAISS_DIR to the \
             prefix tools/faiss/build_faiss.sh installed it into"
        ),
    };
    let lib = prefix.join("lib");
    for name in ["libfaiss.a", "libfaiss_c.a"] {
        if !lib.join(name).is_file() {
            panic!(
                "OTZARIA_FAISS_DIR={}: {} is missing; build it with tools/faiss/build_faiss.sh",
                prefix.display(),
                lib.join(name).display()
            );
        }
    }
    println!(
        "cargo:rerun-if-changed={}",
        lib.join("libfaiss.a").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        lib.join("libfaiss_c.a").display()
    );
    println!("cargo:rustc-link-search=native={}", lib.display());
    // The C API first: it is what references the core library.
    println!("cargo:rustc-link-lib=static=faiss_c");
    println!("cargo:rustc-link-lib=static=faiss");

    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    // OpenMP: static from the prefix where the script put one, else the platform's own
    // runtime; OTZARIA_FAISS_OPENMP names another (`static=…` or `dylib=…`).
    let openmp = match env::var("OTZARIA_FAISS_OPENMP") {
        Ok(spec) if !spec.is_empty() => spec,
        _ if lib.join("libomp.a").is_file() => "static=omp".to_owned(),
        _ if os == "linux" => "dylib=gomp".to_owned(),
        _ => "dylib=omp".to_owned(),
    };
    println!("cargo:rustc-link-lib={openmp}");

    match os.as_str() {
        "macos" | "ios" => {
            println!("cargo:rustc-link-lib=framework=Accelerate");
            println!("cargo:rustc-link-lib=dylib=c++");
        }
        "linux" | "android" => {
            println!("cargo:rustc-link-lib=static=openblas");
            println!("cargo:rustc-link-lib=dylib=stdc++");
            println!("cargo:rustc-link-lib=dylib=m");
        }
        other => panic!("feature `faiss-ivf` has no link recipe for target os `{other}`"),
    }
}
