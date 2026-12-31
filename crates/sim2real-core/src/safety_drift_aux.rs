//! Pure helper math for `SafetyDriftGuard`:
//! 1-step command-acceleration phase-lag Welford flutter observer & lexicographic L0..L4 cascade.

use crate::params::CalibratedParams;
use crate::step_io::ema_alpha_dt;

/// Sensor-rate Welford acceleration-reversal + 1-step command-acceleration phase-lag observer.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn update_flutter_lag_observer(
    prev_vel: &mut [f64; 2], prev_acc: &mut [f64; 2],
    acc_n: &mut f64, acc_mean: &mut f64, acc_m2: &mut f64, flutter_ema: &mut f64,
    vt: [f64; 2], u_prev_t: [f64; 2], omega_n_nd: f64, chi_calm_lag: f64, dt_obs_nd: f64,
) -> bool {
    let mut ep2_inst = 0.0_f64;
    let mut acc_v = [0.0_f64; 2];
    for (ax, &v_ax) in vt.iter().enumerate() {
        let acc = (v_ax - prev_vel[ax]) / dt_obs_nd.max(1e-6);
        acc_v[ax] = acc;
        if acc * prev_acc[ax] < -1e-12 {
            let swing = (acc - prev_acc[ax]).abs();
            let w_std = if *acc_n >= 3.0 { (*acc_m2 / (*acc_n - 1.0)).sqrt() } else { 0.0 };
            let floor = omega_n_nd * omega_n_nd * 0.65;
            let excess = (swing - (*acc_mean + 2.0 * w_std).max(floor)).max(0.0);
            if *flutter_ema < 0.18 && (*acc_n < 6.0 || excess <= 0.0) {
                *acc_n += 1.0;
                let delta = swing - *acc_mean;
                *acc_mean += delta / *acc_n;
                *acc_m2 += delta * (swing - *acc_mean);
            }
            if excess > 0.0 { ep2_inst += (excess / (w_std + floor)).clamp(0.0, 5.0); }
        }
        (prev_vel[ax], prev_acc[ax]) = (v_ax, acc);
    }
    let opp = -(u_prev_t[0] * acc_v[0] + u_prev_t[1] * acc_v[1]);
    let e_lag = (opp.max(0.0) / (omega_n_nd * omega_n_nd * (u_prev_t[0].hypot(u_prev_t[1]) + 0.04)) - 0.65).max(0.0) * chi_calm_lag;
    ep2_inst += e_lag.min(2.5);
    let a_base = if ep2_inst > *flutter_ema { 0.18 + 0.14 * chi_calm_lag } else { 0.09 - 0.04 * chi_calm_lag };
    let a_ema = ema_alpha_dt(a_base, dt_obs_nd);
    *flutter_ema = (1.0 - a_ema) * *flutter_ema + a_ema * ep2_inst.min(5.0);
    *flutter_ema > 0.90 || ep2_inst > 2.2
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct LexCascadeOut {
    pub fn_cmd: f64, pub frag_cap: f64, pub vm_factor: f64, pub ft_cap: f64,
    pub l1_slack: f64, pub lambda_a: f64, pub l2_excess: f64, pub kd_brake_nd: f64, pub lex_level: u8,
}

/// Lexicographic L0..L4 cascade with yield-safe L2 boost, unchoked L2 cone, & passive Lyapunov tail-barrier.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn eval_lex_cascade(
    mu_hat: f64, vt: [f64; 2], chi_eff: f64, yield_idx: f64, probe_fn_cap: f64,
    probing_active: bool, tgt_fn_nd: f64, semenov: f64, tank_e: f64, tank_min: f64,
    flutter_ema: f64, bw_scale: f64, kd_nd: f64, unrecoverable: bool, enable_m6: bool, p: &CalibratedParams,
) -> LexCascadeOut {
    let mut ft_cap = (mu_hat * tgt_fn_nd.max(0.05) * p.ft_cone_scale).clamp(0.055, 0.22);
    let (mut lex_level, mut fn_cmd, mut lambda_a, mut l2_excess) = (4u8, tgt_fn_nd, 1.0_f64, 0.0_f64);
    if probing_active || unrecoverable { lex_level = 3; }
    if !unrecoverable && chi_eff > 0.36 {
        lex_level = 2;
        l2_excess = ((chi_eff - 0.36) / 0.56).clamp(0.0, 1.0);
        let fl_calm = ((0.18 - flutter_ema) / 0.06).clamp(0.0, 1.0);
        fn_cmd = (fn_cmd * (1.0 + p.l2_fn_boost * l2_excess * bw_scale * fl_calm)).min(0.18);
        lambda_a = (1.0 - 0.38 * l2_excess).clamp(0.62, 1.0);
        ft_cap *= 0.5 + 0.5 * lambda_a;
    }
    let vt_sq_n = (vt[0] * vt[0] + vt[1] * vt[1]) / (0.08 * 0.08);
    let kd_brake_nd = kd_nd * (1.0 + p.l2_kd_brake * l2_excess * bw_scale + 0.65 * bw_scale * bw_scale * vt_sq_n.tanh());
    let vm_factor = (1.0 / (1.0 + 3.0 * mu_hat.clamp(0.1, 1.2).powi(2)).sqrt()).clamp(0.42, 1.0);
    let thermal_scale = if semenov > 0.85 { (1.0 / (1.0 + (semenov - 0.85))).clamp(0.55, 1.0) } else { 1.0 };
    let frag_cap = probe_fn_cap * 0.86 * vm_factor * (1.0 - 0.45 * yield_idx).clamp(0.45, 1.0) * thermal_scale;
    let l1_slack = (fn_cmd - frag_cap).max(0.0);
    if l1_slack > 0.0 { fn_cmd = frag_cap; lex_level = 1; }
    let tank_w = ((tank_e - tank_min) / (tank_min * 0.25).max(1e-6)).clamp(0.0, 1.0);
    if enable_m6 && tank_w < 1.0 { lex_level = 0; ft_cap *= 0.72 + 0.28 * tank_w; }
    LexCascadeOut { fn_cmd: fn_cmd.clamp(0.010, 0.30), frag_cap, vm_factor, ft_cap, l1_slack, lambda_a, l2_excess, kd_brake_nd, lex_level }
}
