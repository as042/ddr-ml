//! `ddr_footing`, a Python module whose `analyze` is the `ddr-footing` program as a function.

use std::panic::{self, AssertUnwindSafe};

use ::ddr_footing::analysis::{analysis_json, analyze_args};
use ::ddr_footing::sim_loader::SimFile;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// What `ddr-footing - <difficulty> [flags]...` prints for a simfile's text, as a string of JSON. A simfile, difficulty or
/// flag it can't take raises ValueError with the message the program would print. Other Python threads run meanwhile.
#[pyfunction]
#[pyo3(signature = (simfile, difficulty, flags = Vec::new()))]
fn analyze(
    py: Python<'_>,
    simfile: String,
    difficulty: String,
    flags: Vec<String>,
) -> PyResult<String> {
    py.detach(move || {
        panic::catch_unwind(AssertUnwindSafe(|| run(&simfile, difficulty, flags))).unwrap_or_else(
            |panic| {
                let why = panic
                    .downcast_ref::<&str>()
                    .copied()
                    .or(panic.downcast_ref::<String>().map(String::as_str));
                Err(format!(
                    "ddr-footing panicked: {}",
                    why.unwrap_or("no message")
                ))
            },
        )
    })
    .map_err(PyValueError::new_err)
}

fn run(text: &str, difficulty: String, flags: Vec<String>) -> Result<String, String> {
    let args: Vec<String> = ["-".to_string(), difficulty]
        .into_iter()
        .chain(flags)
        .collect();
    let given = analyze_args(&args)?;
    let sim = SimFile::parse(text).map_err(|e| e.to_string())?;
    analysis_json(
        &sim,
        given.difficulty,
        &given.costs,
        &given.settings,
        given.footing,
        ::ddr_footing::fingerprint(),
    )
}

#[pymodule]
fn ddr_footing(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(analyze, m)?)
}
