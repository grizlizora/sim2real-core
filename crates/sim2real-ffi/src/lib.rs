//! C ABI boundary for libsim2real_core — cdylib + staticlib, zero physics duplication.

#![allow(unsafe_code)]

use sim2real_core::{
    run_fisher_and_energy_audit, AblationFlags, ContactState, ControlStepInput, ControlStepOutput,
    CoreConfig, CoreController, ScaleConfig,
};
use sim2real_oracle::{buckingham_pi_rg_invariance, evaluate_m4_suite, CoreBlackBox};

#[derive(Debug)]
pub struct Sim2RealHandle {
    inner: CoreController,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Sim2RealM4Summary {
    pub episodes: u32, pub risk_p999: f64, pub k1_max_slip: f64, pub k1_lead_ms: f64,
    pub k2_stress_p999: f64, pub k3_chattering_rms: f64, pub k4_drift_ratio: f64,
    pub prod_efficiency: f64, pub passivity_violation: f64, pub fisher_rho_leak: f64,
    pub rg_invariance_err: f64, pub max_reflux_ulp: i64, pub hash_digest: u64,
}

#[no_mangle]
pub extern "C" fn sim2real_contact_state_size() -> usize { core::mem::size_of::<ContactState>() }

#[no_mangle]
pub extern "C" fn sim2real_core_new(m_ref: f64, l_ref: f64, t_ref: f64) -> *mut Sim2RealHandle {
    let mut cfg = CoreConfig::nominal();
    if m_ref.is_finite() && l_ref.is_finite() && t_ref.is_finite() && m_ref > 0.0 && l_ref > 0.0 && t_ref > 0.0 {
        cfg.scale = ScaleConfig { m_ref, l_ref, t_ref, temp_ref_k: 298.15 };
    }
    Box::into_raw(Box::new(Sim2RealHandle { inner: CoreController::new(cfg) }))
}

/// # Safety
/// `handle` must be a valid pointer returned by `sim2real_core_new`.
#[no_mangle]
pub unsafe extern "C" fn sim2real_core_reset(handle: *mut Sim2RealHandle, m_ref: f64, l_ref: f64, t_ref: f64) -> i32 {
    if handle.is_null() { return -1; }
    let mut cfg = (*handle).inner.config;
    if m_ref.is_finite() && l_ref.is_finite() && t_ref.is_finite() && m_ref > 0.0 && l_ref > 0.0 && t_ref > 0.0 {
        cfg.scale = ScaleConfig { m_ref, l_ref, t_ref, temp_ref_k: 298.15 };
    }
    (*handle).inner.reset(cfg);
    0
}

/// # Safety
/// `handle` must be a valid pointer returned by `sim2real_core_new`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn sim2real_core_set_ablations(
    handle: *mut Sim2RealHandle, m1: u8, m2: u8, m3: u8, m4: u8, m5: u8, m6: u8, m7_m8: u8,
) -> i32 {
    if handle.is_null() { return -1; }
    (*handle).inner.config.ablation = AblationFlags {
        enable_m1_tactile: m1 != 0, enable_m2_probing: m2 != 0, enable_m3_drift_abf: m3 != 0,
        enable_m4_oustaloup: m4 != 0, enable_m5_solver: m5 != 0, enable_m6_tank_guard: m6 != 0,
        enable_m7_m8_topo_hom: m7_m8 != 0,
    };
    0
}

/// # Safety
/// `handle` must be a pointer returned by `sim2real_core_new` or null.
#[no_mangle]
pub unsafe extern "C" fn sim2real_core_free(handle: *mut Sim2RealHandle) {
    if !handle.is_null() { drop(Box::from_raw(handle)); }
}

/// # Safety
/// `handle`, `inp`, and `out` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn sim2real_core_step(
    handle: *mut Sim2RealHandle, inp: *const ControlStepInput, out: *mut ControlStepOutput,
) -> i32 {
    if handle.is_null() || inp.is_null() || out.is_null() { return -1; }
    *out = (*handle).inner.step(&*inp);
    0
}

/// # Safety
/// `handle` and `state_out` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn sim2real_core_state(handle: *const Sim2RealHandle, state_out: *mut ContactState) -> i32 {
    if handle.is_null() || state_out.is_null() { return -1; }
    *state_out = (*handle).inner.state;
    0
}

#[no_mangle]
pub extern "C" fn sim2real_fisher_leak() -> f64 { run_fisher_and_energy_audit().rho_leak }

#[no_mangle]
pub extern "C" fn sim2real_run_m4_summary() -> Sim2RealM4Summary {
    let mut core = CoreBlackBox::full();
    let rep = evaluate_m4_suite(&mut core, ScaleConfig::nominal());
    let fisher = run_fisher_and_energy_audit();
    let rg_err = buckingham_pi_rg_invariance(&mut core);
    // Clamped conversion i128 -> i64 prevents silent truncation!
    let reflux_clamped = rep.max_reflux_ulp.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    Sim2RealM4Summary {
        episodes: rep.episodes as u32, risk_p999: rep.risk_p999, k1_max_slip: rep.k1_max_slip,
        k1_lead_ms: rep.k1_lead_ms, k2_stress_p999: rep.k2_stress_p999,
        k3_chattering_rms: rep.k3_chattering_rms, k4_drift_ratio: rep.k4_drift_ratio,
        prod_efficiency: rep.prod_efficiency, passivity_violation: rep.passivity_violation,
        fisher_rho_leak: fisher.rho_leak, rg_invariance_err: rg_err,
        max_reflux_ulp: reflux_clamped, hash_digest: rep.hash_digest,
    }
}

#[cfg(test)]
mod abi_sync_tests {
    use super::*;
    use core::mem::{align_of, size_of};

    #[test]
    fn ffi_header_abi_layout_and_symbols_match() {
        assert_eq!(sim2real_contact_state_size(), 248);
        assert_eq!(align_of::<ContactState>(), 8);
        assert_eq!(size_of::<Sim2RealM4Summary>(), 13 * 8);
        let h_src = include_str!("../include/sim2real_core.h");
        for sym in ["sim2real_core_new", "sim2real_core_reset", "sim2real_core_set_ablations", "sim2real_core_free", "sim2real_core_step", "sim2real_core_state", "sim2real_fisher_leak", "sim2real_run_m4_summary"] {
            assert!(h_src.contains(sym), "Missing header declaration: {sym}");
        }
    }
}
