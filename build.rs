//! Links the static FAISS that `tools/faiss/build_faiss.sh` installs, for feature
//! `faiss-ivf` only. Without the feature this does nothing, so a default build links
//! exactly what it did before.

use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var_os("CARGO_FEATURE_FAISS_IVF").is_none() {
        return;
    }
    let target = env::var("TARGET").unwrap_or_default();
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let msvc = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");

    // A prefix per target (`OTZARIA_FAISS_DIR_<triple>`, dashes or underscores) for builds
    // that cross-compile several targets in one environment, else the one prefix.
    let per_target = [
        format!("OTZARIA_FAISS_DIR_{target}"),
        format!("OTZARIA_FAISS_DIR_{}", target.replace('-', "_")),
        "OTZARIA_FAISS_DIR".to_owned(),
    ];
    for var in &per_target {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rerun-if-env-changed=OTZARIA_FAISS_OPENMP");
    let prefix = per_target
        .iter()
        .find_map(|var| env::var_os(var).filter(|dir| !dir.is_empty()))
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            panic!(
                "feature `faiss-ivf` links a prebuilt static FAISS: set OTZARIA_FAISS_DIR (or \
                 OTZARIA_FAISS_DIR_{target}) to the prefix tools/faiss/build_faiss.sh \
                 installed it into"
            )
        });

    // The script records the target it built for; another target's libraries would
    // fail later, in the linker, with far less to go on.
    if let Ok(built_for) = fs::read_to_string(prefix.join("TARGET")) {
        let built_for = built_for.trim();
        if built_for != target {
            panic!(
                "OTZARIA_FAISS_DIR={} holds FAISS built for {built_for}, not {target}; run \
                 tools/faiss/build_faiss.sh --target {target}",
                prefix.display()
            );
        }
    }

    let lib = prefix.join("lib");
    let file = |name: &str| {
        if msvc {
            lib.join(format!("{name}.lib"))
        } else {
            lib.join(format!("lib{name}.a"))
        }
    };
    for name in ["faiss", "faiss_c"] {
        let path = file(name);
        if !path.is_file() {
            panic!(
                "OTZARIA_FAISS_DIR={}: {} is missing; build it with tools/faiss/build_faiss.sh",
                prefix.display(),
                path.display()
            );
        }
        println!("cargo:rerun-if-changed={}", path.display());
    }
    println!("cargo:rustc-link-search=native={}", lib.display());
    // On ELF targets the archives go to the final link as they are, not copied into the
    // rlib: rustc's archive reader fails on GNU-built ones ("The end of the file was
    // unexpectedly encountered"), which the system linker reads fine.
    let static_kind = if os == "linux" || os == "android" {
        "static:-bundle"
    } else {
        "static"
    };
    // The C API first: it is what references the core library.
    println!("cargo:rustc-link-lib={static_kind}=faiss_c");
    println!("cargo:rustc-link-lib={static_kind}=faiss");

    // OpenMP: static from the prefix where the script put one, else the platform's own
    // runtime; OTZARIA_FAISS_OPENMP names another (`static=…` or `dylib=…`). MSVC's
    // objects name vcomp themselves (`/openmp`), as they do the C++ runtime.
    let openmp = match env::var("OTZARIA_FAISS_OPENMP") {
        Ok(spec) if !spec.is_empty() => Some(spec),
        _ if msvc => None,
        _ if file("omp").is_file() => Some(format!("{static_kind}=omp")),
        _ if os == "linux" => Some("dylib=gomp".to_owned()),
        _ => Some("dylib=omp".to_owned()),
    };
    if let Some(openmp) = openmp {
        println!("cargo:rustc-link-lib={openmp}");
    }

    match os.as_str() {
        "macos" | "ios" => {
            println!("cargo:rustc-link-lib=framework=Accelerate");
            println!("cargo:rustc-link-lib=dylib=c++");
        }
        "linux" => {
            println!("cargo:rustc-link-lib={static_kind}=openblas");
            println!("cargo:rustc-link-lib=dylib=stdc++");
            println!("cargo:rustc-link-lib=dylib=m");
        }
        "android" => {
            println!("cargo:rustc-link-lib={static_kind}=openblas");
            // The NDK's static C++ runtime, which FAISS was compiled against; the
            // linker finds it in the NDK's sysroot.
            println!("cargo:rustc-link-lib=c++_static");
            println!("cargo:rustc-link-lib=c++abi");
            println!("cargo:rustc-link-lib=dylib=dl");
            println!("cargo:rustc-link-lib=dylib=m");
        }
        "windows" if msvc => println!("cargo:rustc-link-lib=static=openblas"),
        other => panic!("feature `faiss-ivf` has no link recipe for target `{target}` ({other})"),
    }
}
