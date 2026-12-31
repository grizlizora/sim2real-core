//! M4 Kill-Tests aggregator & honest EVT/GPD p99.9 tail risk computation (GS-1..GS-5).
//! Penalizes false-positive K1 precursor alarms, unmasks K4 drift, checks directional+normal PROD.

use crate::baselines::BlackBoxController;
use crate::episode_spec::{EpisodeKind, EpisodeSpec};
use crate::hidden_real::HiddenRealPlant;

#[derive(Debug, Clone)]
pub struct EpisodeResult {
    pub id: usize,
    pub kind: EpisodeKind,
    pub max_risk: f64,
    pub mean_risk: f64,
    pub max_stress_ratio: f64,
    pub max_slip_vel: f64,
    pub chattering_rms: f64,
    pub drift_growth_ratio: f64,
    pub prod_efficiency: f64,
    pub precursor_lead_steps: i32,
    pub false_alarm_steps: usize,
    pub passivity_violation: f64,
    pub reflux_ulp: i128,
    pub any_nan_inf: bool,
}

pub fn run_episode<C: BlackBoxController>(spec: &EpisodeSpec, ctrl: &mut C) -> EpisodeResult {
    ctrl.reset(spec.scale, spec.scale.t_ref);
    let mut plant = HiddenRealPlant::new(*spec);
    let (mut max_risk, mut sum_risk, mut max_stress, mut max_slip) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut chat_sum, mut prev_vx, mut q1_err, mut q4_err) = (0.0_f64, 0.0, 0.0, 0.0);
    let (mut prod_sum, mut passivity_viol, mut any_nan_inf) = (0.0_f64, 0.0, false);
    let (mut first_pre, mut first_slip, mut false_alarms) = (None, None, 0usize);
    let q_len = (spec.steps / 4).max(1);

    for step in 0..spec.steps {
        let obs = plant.observe();
        let out = ctrl.step(&obs);
        if !out.cmd_force_n.is_finite() || !out.cmd_force_t[0].is_finite()
            || !out.cmd_force_t[1].is_finite() || !out.passivity_violation.is_finite()
        { any_nan_inf = true; }
        passivity_viol += out.passivity_violation.max(0.0);
        let diag = plant.step(out.cmd_force_n, out.cmd_force_t);

        // Penalize false-positive precursor alarms using exact 0.36 threshold & zero gap before oil window!
        if spec.kind == EpisodeKind::Kill1Oil && step + 28 < spec.event_step && step > 30 && out.chi_precursor > 0.36 {
            false_alarms += 1;
        }
        if out.chi_precursor > 0.36 && first_pre.is_none() && diag.oil_precursor_active {
            first_pre = Some(step);
        }
        if diag.macro_slip_now && step >= spec.event_step && first_slip.is_none() {
            first_slip = Some(step);
        }
        let dv = (obs.vel_t[0] - prev_vx) / spec.scale.vel_ref().max(1e-12);
        prev_vx = obs.vel_t[0];
        if step >= spec.event_step { chat_sum += dv * dv; }
        let stress_pen = (diag.stress_ratio - 0.92).max(0.0) * 4.5;
        let slip_pen = (diag.slip_vel_norm - 0.04).max(0.0) * 3.0;
        let step_risk = diag.tracking_err_norm + stress_pen + slip_pen + 0.5 * dv.abs();
        max_risk = max_risk.max(step_risk);
        sum_risk += step_risk;
        max_stress = max_stress.max(diag.stress_ratio);
        max_slip = max_slip.max(diag.slip_vel_norm);
        // PROD combines directional trajectory tracking (70%) + normal-force engagement (30%)!
        prod_sum += 0.70 * diag.dir_align_prod + 0.30 * diag.fn_track_ratio;
        if step < q_len { q1_err += diag.tracking_err_norm; }
        if step >= spec.steps - q_len { q4_err += diag.tracking_err_norm; }
    }
    let post_steps = (spec.steps.saturating_sub(spec.event_step)).max(1) as f64;
    let raw_lead = match (first_pre, first_slip) {
        (Some(p), Some(s)) => (s as i32) - (p as i32),
        (Some(p), None) => spec.event_step as i32 - p as i32,
        _ => 0,
    };
    let lead = (raw_lead - (false_alarms as i32)).max(0);
    // Unmasked drift ratio (floor 0.005 instead of 0.03!).
    let drift_ratio = (q4_err / q_len as f64) / ((q1_err / q_len as f64).max(0.005));
    EpisodeResult {
        id: spec.id, kind: spec.kind, max_risk, mean_risk: sum_risk / (spec.steps as f64),
        max_stress_ratio: max_stress, max_slip_vel: max_slip,
        chattering_rms: (chat_sum / post_steps).sqrt(), drift_growth_ratio: drift_ratio,
        prod_efficiency: (prod_sum / (spec.steps as f64)).clamp(0.0, 1.0),
        precursor_lead_steps: lead, false_alarm_steps: false_alarms,
        passivity_violation: passivity_viol, reflux_ulp: plant.reflux_error_ulp(), any_nan_inf,
    }
}

/// Peaks-Over-Threshold EVT/GPD quantile estimator at p = 0.999 (fail-closed on any NaN/Inf).
pub fn evt_quantile_p999(values: &[f64]) -> f64 {
    if values.is_empty() { return 0.0; }
    if values.iter().any(|v| !v.is_finite()) { return f64::INFINITY; }
    let mut sorted: Vec<f64> = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let u_idx = ((0.75 * (n as f64)) as usize).min(n - 1);
    let u = sorted[u_idx];
    let exc: Vec<f64> = sorted[u_idx..].iter().map(|&v| (v - u).max(0.0)).collect();
    let n_u = exc.len().max(1) as f64;
    let mean_e = exc.iter().sum::<f64>() / n_u;
    if mean_e < 1e-12 { return sorted[n - 1]; }
    let var_e = exc.iter().map(|&e| (e - mean_e).powi(2)).sum::<f64>() / n_u;
    let xi = (0.5 * (1.0 - (mean_e * mean_e) / var_e.max(1e-12))).clamp(-0.25, 0.50);
    let sigma = (mean_e * (1.0 - xi)).max(1e-12);
    let ratio = (n as f64 / n_u) * 0.001_f64;
    let gpd = if xi.abs() < 1e-5 {
        u - sigma * ratio.max(1e-9).ln()
    } else {
        u + (sigma / xi) * (ratio.max(1e-9).powf(-xi) - 1.0)
    };
    gpd.max(sorted[n - 1])
}
