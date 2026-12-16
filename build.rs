//! Build provenance, embedded as compile-time environment variables
//! (read with `env!("RF_GIT")` etc.):
//!
//! * `RF_GIT`        `git describe --always --dirty --abbrev=12` ("unknown" outside git);
//! * `RF_RUSTC`      `rustc -V` of the compiler that builds the crate;
//! * `RF_TARGET_CPU` the `-C target-cpu=` of RUSTFLAGS ("default" if none).
//!
//! The script reruns when the sources, Cargo.lock, this file, the checked-out
//! branch (HEAD and the ref it points to) or the index change, so a build
//! after a working-tree edit of src/ records "-dirty". Edits outside src/
//! (docs, tools) do not trigger a rerun and so are not reflected in RF_GIT.

use std::path::PathBuf;
use std::process::Command;

/// Output of `git ARGS` in the crate directory, trimmed; None if git fails.
fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok().filter(|o| o.status.success())?;
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// The value of `-C target-cpu=...` (or `-Ctarget-cpu=...`) in the encoded RUSTFLAGS.
fn target_cpu(encoded: &str) -> Option<String> {
    let flags: Vec<&str> = encoded.split('\x1f').collect();
    flags.iter().enumerate().find_map(|(i, f)| {
        let kv = if *f == "-C" { flags.get(i + 1).copied()? } else { f.strip_prefix("-C")? };
        kv.strip_prefix("target-cpu=").map(str::to_string)
    })
}

fn main() {
    let rev = git(&["describe", "--always", "--dirty", "--abbrev=12"]).unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=RF_GIT={rev}");

    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let version = Command::new(rustc)
        .arg("-V")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map_or_else(|| "unknown".into(), |o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    println!("cargo:rustc-env=RF_RUSTC={version}");

    let cpu = target_cpu(&std::env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default());
    println!("cargo:rustc-env=RF_TARGET_CPU={}", cpu.as_deref().unwrap_or("default"));

    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=Cargo.lock");
    println!("cargo:rerun-if-changed=build.rs");
    // HEAD, the branch ref it points to and the index. `git rev-parse
    // --git-path` resolves them in a worktree too (where .git is a file).
    // Only existing files are listed: a missing one would rerun every build.
    let mut paths = vec!["HEAD".to_string(), "index".to_string(), "packed-refs".to_string()];
    if let Some(head_ref) = git(&["symbolic-ref", "-q", "HEAD"]) {
        paths.push(head_ref);
    }
    for p in paths {
        if let Some(path) = git(&["rev-parse", "--git-path", &p]).map(PathBuf::from) {
            if path.exists() {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }
    }
}
