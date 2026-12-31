//! PyO3 Python extension `sim2real_core` wrapping sim2real-core & sim2real-oracle.
#![allow(unsafe_code)]

mod baselines_py;
mod params_py;

use baselines_py::{run_fisher_audit, run_m4_benchmark, PyAblationFlags, PyBaselineController};
use params_py::{eval_params_suite, nominal_params_dict, parse_params_source};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use ::sim2real_core::{
    detect_sensor_tier, ContactState, ControlStepInput, CoreConfig, CoreController, ScaleConfig, TactileSample,
};

#[pyclass]
#[derive(Debug)]
pub struct PyCoreController { inner: CoreController }

#[allow(clippy::too_many_arguments)]
fn build_input(
    dt: f64, pos_t: [f64; 2], vel_t: [f64; 2], target_pos_t: [f64; 2], target_vel_t: [f64; 2],
    indent_n: f64, vel_n: f64, target_force_n: f64, meas_force_n: f64, meas_force_t: [f64; 2],
    temperature_c: f64, c_norm: f64, c_shear: [f64; 2], edge_ratio: f64, hf_energy: f64, lf_energy: f64, contact_active: bool,
) -> ControlStepInput {
    ControlStepInput {
        dt, pos_t, vel_t, target_pos_t, target_vel_t, indent_n, vel_n, target_force_n, meas_force_n, meas_force_t, temperature_c,
        tactile: TactileSample { c_norm, c_shear, edge_ratio, hf_energy, lf_energy },
        contact_active: u8::from(contact_active && (indent_n > 0.0 || meas_force_n > 0.0)),
    }
}

#[pymethods]
impl PyCoreController {
    #[new]
    #[pyo3(signature = (m_ref=1.0, l_ref=0.01, t_ref=0.001, ablations=None))]
    fn new(m_ref: f64, l_ref: f64, t_ref: f64, ablations: Option<PyAblationFlags>) -> Self {
        let mut cfg = CoreConfig::nominal();
        cfg.scale = ScaleConfig { m_ref, l_ref, t_ref, temp_ref_k: 298.15 };
        if let Some(ab) = ablations { cfg.ablation = ab.inner; }
        Self { inner: CoreController::new(cfg) }
    }

    #[classmethod]
    #[pyo3(signature = (json_or_path, m_ref=1.0, l_ref=0.01, t_ref=0.001, ablations=None))]
    fn with_params_json(_cls: &Bound<'_, pyo3::types::PyType>, json_or_path: &str, m_ref: f64, l_ref: f64, t_ref: f64, ablations: Option<PyAblationFlags>) -> PyResult<Self> {
        let mut cfg = parse_params_source(json_or_path)?;
        cfg.scale = ScaleConfig { m_ref, l_ref, t_ref, temp_ref_k: 298.15 };
        if let Some(ab) = ablations { cfg.ablation = ab.inner; }
        Ok(Self { inner: CoreController::new(cfg) })
    }

    #[pyo3(signature = (m_ref=1.0, l_ref=0.01, t_ref=0.001))]
    fn reset(&mut self, m_ref: f64, l_ref: f64, t_ref: f64) {
        let mut cfg = self.inner.config;
        cfg.scale = ScaleConfig { m_ref, l_ref, t_ref, temp_ref_k: 298.15 };
        self.inner.reset(cfg);
    }

    fn set_ablations(&mut self, ablations: PyAblationFlags) { self.inner.config.ablation = ablations.inner; }

    fn state_snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (s, d) = (&self.inner.state, PyDict::new(py));
        d.set_item("mu_hat", s.mu_hat)?; d.set_item("stiff_hat", s.stiff_hat)?;
        d.set_item("tank_energy", s.tank_energy)?; d.set_item("theta_age", s.theta_age)?;
        d.set_item("chi_precursor", s.chi_precursor)?; d.set_item("alpha_hertz", s.alpha_hertz)?;
        d.set_item("delta_temp", s.delta_temp)?;
        Ok(d)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (dt, pos_t, vel_t, target_pos_t, target_vel_t, indent_n, vel_n, target_force_n, meas_force_n, meas_force_t, temperature_c, c_norm, c_shear, edge_ratio, hf_energy, lf_energy, contact_active=true))]
    fn step_fast(&mut self, dt: f64, pos_t: [f64; 2], vel_t: [f64; 2], target_pos_t: [f64; 2], target_vel_t: [f64; 2],
        indent_n: f64, vel_n: f64, target_force_n: f64, meas_force_n: f64, meas_force_t: [f64; 2], temperature_c: f64,
        c_norm: f64, c_shear: [f64; 2], edge_ratio: f64, hf_energy: f64, lf_energy: f64, contact_active: bool,
    ) -> (f64, f64, f64, f64, f64, f64, u8, f64) {
        let o = self.inner.step(&build_input(dt, pos_t, vel_t, target_pos_t, target_vel_t, indent_n, vel_n,
            target_force_n, meas_force_n, meas_force_t, temperature_c, c_norm, c_shear, edge_ratio, hf_energy, lf_energy, contact_active));
        (o.cmd_force_n, o.cmd_force_t[0], o.cmd_force_t[1], o.chi_precursor, o.yield_index, o.abf_index, o.lex_level, o.passivity_violation)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (dt, pos_t, vel_t, target_pos_t, target_vel_t, indent_n, vel_n, target_force_n, meas_force_n, meas_force_t, temperature_c, c_norm, c_shear, edge_ratio, hf_energy, lf_energy, contact_active=true))]
    fn step<'py>(&mut self, py: Python<'py>, dt: f64, pos_t: [f64; 2], vel_t: [f64; 2], target_pos_t: [f64; 2], target_vel_t: [f64; 2],
        indent_n: f64, vel_n: f64, target_force_n: f64, meas_force_n: f64, meas_force_t: [f64; 2], temperature_c: f64,
        c_norm: f64, c_shear: [f64; 2], edge_ratio: f64, hf_energy: f64, lf_energy: f64, contact_active: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let o = self.inner.step(&build_input(dt, pos_t, vel_t, target_pos_t, target_vel_t, indent_n, vel_n,
            target_force_n, meas_force_n, meas_force_t, temperature_c, c_norm, c_shear, edge_ratio, hf_energy, lf_energy, contact_active));
        let (w, d) = (PyDict::new(py), PyDict::new(py));
        w.set_item("cons_n", o.wrench.cons_n)?; w.set_item("diss_t", o.wrench.diss_t)?;
        w.set_item("mem_n", o.wrench.mem_n)?; w.set_item("mem_t", o.wrench.mem_t)?; w.set_item("res_perp", o.wrench.res_perp)?;
        d.set_item("cmd_force_n", o.cmd_force_n)?; d.set_item("cmd_force_t", o.cmd_force_t)?; d.set_item("wrench", w)?;
        d.set_item("chi_precursor", o.chi_precursor)?; d.set_item("yield_index", o.yield_index)?; d.set_item("abf_index", o.abf_index)?;
        d.set_item("ep2_kappa", o.ep2_kappa)?; d.set_item("probing_active", o.probing_active)?;
        d.set_item("lex_level", o.lex_level)?; d.set_item("passivity_violation", o.passivity_violation)?;
        Ok(d)
    }
}

#[pyfunction]
fn contact_state_bytes() -> usize { core::mem::size_of::<ContactState>() }

#[pyfunction]
fn detect_sensor_tier_id(indent_n: f64, c_norm: f64, c_shear: [f64; 2], edge_ratio: f64, hf_energy: f64) -> u8 {
    detect_sensor_tier(&ControlStepInput { indent_n, tactile: TactileSample { c_norm, c_shear, edge_ratio, hf_energy, lf_energy: 1.0 }, ..Default::default() }) as u8
}

#[pymodule]
fn sim2real_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCoreController>()?; m.add_class::<PyAblationFlags>()?; m.add_class::<PyBaselineController>()?;
    m.add_function(wrap_pyfunction!(contact_state_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(detect_sensor_tier_id, m)?)?;
    m.add_function(wrap_pyfunction!(run_fisher_audit, m)?)?;
    m.add_function(wrap_pyfunction!(run_m4_benchmark, m)?)?;
    m.add_function(wrap_pyfunction!(nominal_params_dict, m)?)?;
    m.add_function(wrap_pyfunction!(eval_params_suite, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pyo3_module_contract_size() { assert_eq!(contact_state_bytes(), 248); }
}
