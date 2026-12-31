//! PyO3 wrappers for AblationFlags & local analytical baseline surrogates (DR, RMA-10Hz, ASAP-delta).

#![allow(unsafe_code)]

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use ::sim2real_core::{run_fisher_and_energy_audit, AblationFlags, ControlStepInput, ScaleConfig, TactileSample};
use sim2real_oracle::{
    buckingham_pi_rg_invariance, run_full_benchmark_and_ablations, AsapMarkovDelta,
    BlackBoxController, CoreBlackBox, DrRobustPd, Rma10Hz,
};

#[pyclass(name = "AblationFlags")]
#[derive(Debug, Clone, Copy)]
pub struct PyAblationFlags {
    pub inner: AblationFlags,
}

#[pymethods]
impl PyAblationFlags {
    #[new]
    #[pyo3(signature = (m1=true, m2=true, m3=true, m4=true, m5=true, m6=true, m7_m8=true))]
    fn new(m1: bool, m2: bool, m3: bool, m4: bool, m5: bool, m6: bool, m7_m8: bool) -> Self {
        Self {
            inner: AblationFlags {
                enable_m1_tactile: m1, enable_m2_probing: m2, enable_m3_drift_abf: m3,
                enable_m4_oustaloup: m4, enable_m5_solver: m5, enable_m6_tank_guard: m6,
                enable_m7_m8_topo_hom: m7_m8,
            },
        }
    }
}

#[derive(Debug)]
enum BaselineKind {
    Dr(DrRobustPd),
    Rma(Rma10Hz),
    Asap(AsapMarkovDelta),
}

#[pyclass]
#[derive(Debug)]
pub struct PyBaselineController {
    kind: BaselineKind,
    scale: ScaleConfig,
}

#[pymethods]
impl PyBaselineController {
    #[new]
    #[pyo3(signature = (name, m_ref=1.0, l_ref=0.01, t_ref=0.001))]
    fn new(name: &str, m_ref: f64, l_ref: f64, t_ref: f64) -> PyResult<Self> {
        let scale = ScaleConfig { m_ref, l_ref, t_ref, temp_ref_k: 298.15 };
        let mut kind = match name.to_ascii_lowercase().as_str() {
            "dr" | "dr_robust_pd" => BaselineKind::Dr(DrRobustPd::new()),
            "rma" | "rma_10hz" => BaselineKind::Rma(Rma10Hz::new()),
            "asap" | "asap_markov_delta" => BaselineKind::Asap(AsapMarkovDelta::new()),
            other => return Err(PyValueError::new_err(format!("Unknown baseline '{other}' (use dr|rma|asap)"))),
        };
        match &mut kind {
            BaselineKind::Dr(c) => c.reset(scale, t_ref),
            BaselineKind::Rma(c) => c.reset(scale, t_ref),
            BaselineKind::Asap(c) => c.reset(scale, t_ref),
        }
        Ok(Self { kind, scale })
    }

    #[pyo3(signature = (m_ref=1.0, l_ref=0.01, t_ref=0.001))]
    fn reset(&mut self, m_ref: f64, l_ref: f64, t_ref: f64) {
        self.scale = ScaleConfig { m_ref, l_ref, t_ref, temp_ref_k: 298.15 };
        match &mut self.kind {
            BaselineKind::Dr(c) => c.reset(self.scale, t_ref),
            BaselineKind::Rma(c) => c.reset(self.scale, t_ref),
            BaselineKind::Asap(c) => c.reset(self.scale, t_ref),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (dt, pos_t, vel_t, target_pos_t, target_vel_t, indent_n, vel_n, target_force_n, meas_force_n, meas_force_t, temperature_c, c_norm, c_shear, edge_ratio, hf_energy, lf_energy, contact_active=true))]
    fn step_fast(
        &mut self, dt: f64, pos_t: [f64; 2], vel_t: [f64; 2], target_pos_t: [f64; 2],
        target_vel_t: [f64; 2], indent_n: f64, vel_n: f64, target_force_n: f64,
        meas_force_n: f64, meas_force_t: [f64; 2], temperature_c: f64, c_norm: f64,
        c_shear: [f64; 2], edge_ratio: f64, hf_energy: f64, lf_energy: f64, contact_active: bool,
    ) -> (f64, f64, f64, f64, f64, f64, u8, f64) {
        let inp = ControlStepInput {
            dt, pos_t, vel_t, target_pos_t, target_vel_t, indent_n, vel_n,
            target_force_n, meas_force_n, meas_force_t, temperature_c,
            tactile: TactileSample { c_norm, c_shear, edge_ratio, hf_energy, lf_energy },
            contact_active: u8::from(contact_active && (indent_n > 0.0 || meas_force_n > 0.0)),
        };
        let o = match &mut self.kind {
            BaselineKind::Dr(c) => c.step(&inp),
            BaselineKind::Rma(c) => c.step(&inp),
            BaselineKind::Asap(c) => c.step(&inp),
        };
        (o.cmd_force_n, o.cmd_force_t[0], o.cmd_force_t[1], o.chi_precursor, o.yield_index, o.abf_index, o.lex_level, o.passivity_violation)
    }
}

#[pyfunction]
pub fn run_fisher_audit<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let rep = run_fisher_and_energy_audit();
    let mut core = CoreBlackBox::full();
    let d = PyDict::new(py);
    d.set_item("rho_leak", rep.rho_leak)?; d.set_item("energy_balance_err", rep.energy_balance_err)?;
    d.set_item("passivity_violation", rep.passivity_violation)?;
    d.set_item("rg_invariance_err", buckingham_pi_rg_invariance(&mut core))?;
    Ok(d)
}

#[pyfunction]
pub fn run_m4_benchmark<'py>(py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
    run_full_benchmark_and_ablations(ScaleConfig::nominal()).into_iter().map(|r| {
        let d = PyDict::new(py);
        d.set_item("name", r.controller_name)?; d.set_item("episodes", r.episodes)?;
        d.set_item("risk_p999", r.risk_p999)?; d.set_item("k1_max_slip", r.k1_max_slip)?;
        d.set_item("k1_lead_ms", r.k1_lead_ms)?; d.set_item("k2_stress_p999", r.k2_stress_p999)?;
        d.set_item("k3_chattering_rms", r.k3_chattering_rms)?; d.set_item("k4_drift_ratio", r.k4_drift_ratio)?;
        d.set_item("prod_efficiency", r.prod_efficiency)?; d.set_item("prod_pass", r.prod_pass)?;
        d.set_item("passivity_violation", r.passivity_violation)?; d.set_item("max_reflux_ulp", r.max_reflux_ulp)?;
        Ok(d)
    }).collect()
}
