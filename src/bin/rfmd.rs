//! `rfmd input.json`: run (or continue) one simulation.

use reactivefluids::run::{Input, run, stop_flag};
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        eprintln!("usage: rfmd input.json");
        return ExitCode::from(2);
    }
    let path = Path::new(&args[1]);
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{}: {e}", path.display());
            return ExitCode::from(2);
        }
    };
    let input: Input = match serde_json::from_str(&text) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("{}: {e}", path.display());
            return ExitCode::from(2);
        }
    };
    let base = path.parent().unwrap_or(Path::new("."));
    match run(&input, base, &stop_flag()) {
        Ok(o) if o.finished => ExitCode::SUCCESS,
        // Stopped by a signal after writing a checkpoint: the batch script
        // resubmits on exit code 3.
        Ok(_) => ExitCode::from(3),
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}
