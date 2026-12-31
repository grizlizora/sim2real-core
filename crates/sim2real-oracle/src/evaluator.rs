//! M4 suite evaluator: GS-1..GS-5 verdicts, PROD gate, & full K1..K4 Buckingham-Pi RG test.

use crate::baselines::BlackBoxController;
use crate::episode_spec::{EpisodeKind, EpisodeSpec};
use crate::kill_tests::{evt_quantile_p999, run_episode, EpisodeResult};
use sim2real_core::ScaleConfig;

#[derive(Debug, Clone)]
pub struct SuiteReport {
    pub controller_name: String,
    pub episodes: usize,
    pub risk_p999: f64,
    pub risk_mean: f64,
    pub k1_max_slip: f64,
    pub k1_lead_ms: f64,
    pub k2_stress_p999: f64,
    pub k3_chattering_rms: f64,
    pub k4_drift_ratio: f64,
    pub prod_efficiency: f64,
    pub prod_pass: bool,
    pub passivity_violation: f64,
    pub max_reflux_ulp: i128,
    pub any_nan_inf: bool,
    pub hash_digest: u64,
}

pub fn evaluate_m4_suite<C: BlackBoxController>(ctrl: &mut C, scale: ScaleConfig) -> SuiteReport {
    let specs = EpisodeSpec::generate_m4_suite(scale);
    let results: Vec<EpisodeResult> = specs.iter().map(|s| run_episode(s, ctrl)).collect();
    summarize_results(ctrl.name(), &results)
}

pub fn summarize_results(name: &str, results: &[EpisodeResult]) -> SuiteReport {
    let risks: Vec<f64> = results.iter().map(|r| r.max_risk).collect();
    let k1: Vec<&EpisodeResult> = results.iter().filter(|r| r.kind == EpisodeKind::Kill1Oil).collect();
    let k2: Vec<f64> = results.iter().filter(|r| r.kind == EpisodeKind::Kill2Fragile).map(|r| r.max_stress_ratio).collect();
    let k3: Vec<&EpisodeResult> = results.iter().filter(|r| r.kind == EpisodeKind::Kill3LagSpike).collect();
    let k4: Vec<&EpisodeResult> = results.iter().filter(|r| r.kind == EpisodeKind::Kill4CliffDrift).collect();
    let risk_p999 = evt_quantile_p999(&risks);
    let risk_mean = results.iter().map(|r| r.mean_risk).sum::<f64>() / (results.len().max(1) as f64);
    let k1_max_slip = k1.iter().map(|r| r.max_slip_vel).fold(0.0_f64, f64::max);
    let k1_lead_ms = k1.iter().map(|r| r.precursor_lead_steps as f64).sum::<f64>() / (k1.len().max(1) as f64);
    let k2_stress_p999 = evt_quantile_p999(&k2);
    let k3_chat = k3.iter().map(|r| r.chattering_rms).fold(0.0_f64, f64::max);
    let k4_drift = k4.iter().map(|r| r.drift_growth_ratio).fold(0.0_f64, f64::max);
    let prod = results.iter().map(|r| r.prod_efficiency).sum::<f64>() / (results.len().max(1) as f64);
    let pass_v = results.iter().map(|r| r.passivity_violation).sum::<f64>();
    let reflux = results.iter().map(|r| r.reflux_ulp.abs()).max().unwrap_or(0);
    let nan = results.iter().any(|r| r.any_nan_inf);
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for r in results {
        h ^= r.max_risk.to_bits();
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    SuiteReport {
        controller_name: name.to_string(), episodes: results.len(), risk_p999, risk_mean,
        k1_max_slip, k1_lead_ms, k2_stress_p999, k3_chattering_rms: k3_chat, k4_drift_ratio: k4_drift,
        prod_efficiency: prod, prod_pass: prod >= 0.72, passivity_violation: pass_v,
        max_reflux_ulp: reflux, any_nan_inf: nan, hash_digest: h,
    }
}

/// Buckingham-Pi RG invariance on arbitrary `EpisodeSpec` slice (zero M4 leakage on train seeds).
pub fn buckingham_pi_rg_invariance_on_specs<C: BlackBoxController>(
    ctrl: &mut C, specs: &[EpisodeSpec], base_scale: ScaleConfig,
) -> f64 {
    let probe_ids = [0usize, 64, 80, 84, 88];
    let transforms = [
        (0.1, 0.5, 2.0, 0.0),
        (10.0, 2.0, 0.25, 0.0),
        (0.25, 10.0, 0.1, 25.0),
        (4.0, 0.1, 10.0, -15.0),
    ];
    let mut max_rel_err = 0.0_f64;
    for &idx in &probe_ids {
        if idx >= specs.len() { continue; }
        let base_ep = run_episode(&specs[idx], ctrl);
        for (am, al, at, dt_k) in transforms {
            let mut sp = specs[idx];
            let mut sc = base_scale.scaled(am, al, at);
            sc.temp_ref_k += dt_k;
            sp.scale = sc;
            let res = run_episode(&sp, ctrl);
            let rel = (res.max_risk - base_ep.max_risk).abs() / base_ep.max_risk.abs().max(1e-9);
            max_rel_err = max_rel_err.max(rel);
        }
    }
    max_rel_err
}

/// Buckingham-Pi RG invariance across canonical Sobol + ALL 4 Kill-Tests (K1..K4) + WLF shift.
pub fn buckingham_pi_rg_invariance<C: BlackBoxController>(ctrl: &mut C) -> f64 {
    let base_scale = ScaleConfig::nominal();
    let specs = EpisodeSpec::generate_m4_suite(base_scale);
    buckingham_pi_rg_invariance_on_specs(ctrl, &specs, base_scale)
}
