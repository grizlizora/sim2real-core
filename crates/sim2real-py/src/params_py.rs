//! PyO3 SHA-256 verified CalibratedParams loader & zero-leakage split evaluator.

#![allow(unsafe_code)]

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use sim2real_cli::params_io::{load_params_file, parse_and_verify_params_json};
use ::sim2real_core::{CalibratedParams, CoreConfig, ScaleConfig};
use sim2real_oracle::evaluator::summarize_results;
use sim2real_oracle::{buckingham_pi_rg_invariance_on_specs, run_episode, CoreBlackBox, EpisodeSpec};
use std::path::Path;

pub fn parse_params_source(json_or_path: &str) -> PyResult<CoreConfig> {
    let trimmed = json_or_path.trim_start();
    let res = if trimmed.starts_with('{') {
        parse_and_verify_params_json(trimmed)
    } else {
        load_params_file(Path::new(json_or_path))
    };
    res.map_err(PyValueError::new_err)
}

#[pyfunction]
pub fn nominal_params_dict<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (k, v) in CalibratedParams::nominal().as_named_pairs() {
        d.set_item(k, v)?;
    }
    Ok(d)
}

/// Evaluate SHA-256-verified `params_json` on an independent seed-offset M4 suite (`seed_offset = 0` is canonical M4).
#[pyfunction]
#[pyo3(signature = (params_json, seed_offset=0, include_rg=false))]
pub fn eval_params_suite<'py>(
    py: Python<'py>, params_json: &str, seed_offset: u64, include_rg: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = parse_params_source(params_json)?;
    let sc = ScaleConfig::nominal();
    let mut specs = EpisodeSpec::generate_m4_suite(sc);
    if seed_offset != 0 {
        for sp in &mut specs { sp.seed = sp.seed.wrapping_add(seed_offset); }
    }
    let mut ctrl = CoreBlackBox::with_config("Calibrated", cfg);
    let results: Vec<_> = specs.iter().map(|s| run_episode(s, &mut ctrl)).collect();
    let rep = summarize_results("Calibrated", &results);
    let rg_err = if include_rg { buckingham_pi_rg_invariance_on_specs(&mut ctrl, &specs, sc) } else { 0.0 };
    let d = PyDict::new(py);
    d.set_item("risk_p999", rep.risk_p999)?;
    d.set_item("k1_max_slip", rep.k1_max_slip)?;
    d.set_item("k1_lead_ms", rep.k1_lead_ms)?;
    d.set_item("k2_stress_p999", rep.k2_stress_p999)?;
    d.set_item("k3_chattering_rms", rep.k3_chattering_rms)?;
    d.set_item("k4_drift_ratio", rep.k4_drift_ratio)?;
    d.set_item("prod_efficiency", rep.prod_efficiency)?;
    d.set_item("prod_pass", rep.prod_pass)?;
    d.set_item("passivity_violation", rep.passivity_violation)?;
    d.set_item("max_reflux_ulp", rep.max_reflux_ulp)?;
    d.set_item("any_nan_inf", rep.any_nan_inf)?;
    d.set_item("rg_invariance_err", rg_err)?;
    Ok(d)
}
