//! `ddr-footing`: `ddr-trainer analyze` on its own, built with no machine learning.

use std::{io, process::ExitCode};

use ddr_footing::analysis::{analysis_json, analyze_args, analyze_usage};
use ddr_footing::sim_loader::SimFile;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(&args[..], [only] if only == "--help") {
        println!("{}", analyze_usage().replacen("analyze", "ddr-footing", 1));
        return ExitCode::SUCCESS;
    }
    match run(&args) {
        Ok(json) => {
            println!("{json}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<String, String> {
    let given = analyze_args(args)?;
    let sim = if given.simfile == "-" {
        let text = io::read_to_string(io::stdin()).map_err(|e| format!("stdin: {e}"))?;
        SimFile::parse(&text).map_err(|e| format!("stdin: {e}"))?
    } else {
        SimFile::from_file(given.simfile).map_err(|e| format!("{}: {e}", given.simfile))?
    };
    analysis_json(
        &sim,
        given.difficulty,
        &given.costs,
        &given.settings,
        given.footing,
        ddr_footing::fingerprint(),
    )
}
