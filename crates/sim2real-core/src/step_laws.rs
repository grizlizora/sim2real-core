//! Step Control Laws: Coherence-Gated Cauchy-PE mu_hat, Overspeed/M5 FF, & SO(2) Cone Anti-Windup.

use crate::homotopy_m8::homotopy_trust_region_accept;
use crate::params::CalibratedParams;
use crate::safety_drift::SafetyDriftOut;
use crate::step_io::{ema_alpha_dt, zoh_decay};

/// Directional coherence-gated redescending Cauchy-PE mu_hat update (fast cliffs, Student-t(3) robust).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn update_mu_cauchy_pe(
    mu_hat: &mut f64, mu_coh_ema: &mut [f64; 2], meas_fn: f64, meas_ft: [f64; 2],
    vt_nd: [f64; 2], vt_mag: f64, v_ref: f64, omega_n_nd: f64, dt_nd: f64,
    abf_index: f64, chi_pre: f64, enable_m3: bool, forget_veto: bool, p: &CalibratedParams,
) {
    if forget_veto || vt_mag <= 1e-6 { return; }
    let f_par = (meas_ft[0] * vt_nd[0] + meas_ft[1] * vt_nd[1]) / vt_mag;
    if f_par <= 0.0 { return; }
    let fn2 = meas_fn * meas_fn;
    let eta_pe = (fn2 / (fn2 + 2.5e-5)) * (vt_mag / (vt_mag + p.mu_pe_vref_scale * v_ref));
    let mu_dir = (f_par / meas_fn.max(0.004)).clamp(0.08, 1.40);
    let (d_mu, c_s) = (mu_dir - *mu_hat, (*mu_hat).max(0.25));
    let psi_c = d_mu / (1.0 + (d_mu / c_s).powi(2));
    let a_coh = ema_alpha_dt(0.22 * eta_pe, dt_nd);
    mu_coh_ema[0] += a_coh * (psi_c - mu_coh_ema[0]);
    mu_coh_ema[1] += a_coh * (psi_c.abs() - mu_coh_ema[1]);
    let wk = (mu_coh_ema[0].abs() / (mu_coh_ema[1] + 0.025)).clamp(0.0, 1.0);
    let coh = wk * wk;
    let psi = d_mu / (1.0 + (1.0 - coh) * (d_mu / c_s).powi(2));
    let m3_t = if enable_m3 { p.mu_m3_gain * abf_index + 2.5 * coh * p.mu_base_gain } else { 0.0 };
    let r1 = (eta_pe * omega_n_nd * (p.mu_base_gain + m3_t + 0.45 * chi_pre)).min(0.85);
    *mu_hat = (*mu_hat + ema_alpha_dt(r1, dt_nd) * psi).clamp(0.08, 1.40);
}

/// Overspeed/M5-trimmed feedforward, radial tanh tail-barrier, & SO(2) friction-cone anti-windup.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn compute_active_tangential(
    err_int_nd: &mut [f64; 2], err_p: [f64; 2], tgt_vel_t: [f64; 2], vt_nd: [f64; 2], vt_mag: f64,
    mu_hat: f64, meas_fn: f64, fn_ff_in: f64, cs_imp_n: f64, kd_q: f64, v_ref: f64, chi_pre: f64,
    s_hom: f64, eta_cert: f64, dt_nd: f64, guard: &SafetyDriftOut, slip_ratio: f64,
    enable_m3: bool, enable_m5: bool, enable_m7_m8: bool, p: &CalibratedParams,
) -> [f64; 2] {
    if guard.unrecoverable_retreat { return [0.0, 0.0]; }
    let _ = eta_cert;
    let creep_ok = !enable_m7_m8 || homotopy_trust_region_accept(vt_mag * s_hom, 0.005);
    let tv_mag = tgt_vel_t[0].hypot(tgt_vel_t[1]);
    let v_exc = (vt_mag - tv_mag).max(0.0);
    let beta_run = v_exc / (v_exc + 2.0 * v_ref);
    let s_bnd = ((slip_ratio - 0.70) / 0.30).clamp(0.0, 1.0);
    let m5_w = 1.0 - if enable_m5 { 0.28 * s_bnd * (0.20 + 0.80 * beta_run) } else { 0.0 };
    let fn_ff = if enable_m5 { fn_ff_in.min(cs_imp_n) } else { fn_ff_in };
    let v_par = (vt_nd[0] * tgt_vel_t[0] + vt_nd[1] * tgt_vel_t[1]) / (tv_mag + 1e-9);
    let v_over = (v_par - tv_mag).max(0.0);
    let g_over = 1.0 / (1.0 + (v_over / (0.6 * v_ref)).powi(2));
    let ff_g = p.ff_base_gain * guard.bw_scale * (1.0 - p.ff_l2_atten * guard.l2_excess) * m5_w * g_over;
    let ff_sc = mu_hat * fn_ff * ff_g * (tv_mag / (0.15 * v_ref)).tanh() / tv_mag.max(1e-9);

    let stick_w = 1.0 / (1.0 + (vt_mag / (2.5 * v_ref)).powi(2));
    let chi_slip = chi_pre * (1.0 - 0.85 * guard.abf_index.min(1.0) * stick_w);
    let chi_calm = ((0.36 - chi_slip) / 0.14).clamp(0.0, 1.0);
    let ep2_calm = ((0.20 - guard.ep2_kappa) / 0.08).clamp(0.0, 1.0);
    let m3_boost = if enable_m3 { 1.10 + 2.80 * guard.abf_index.min(1.0) * guard.sigma_quiet } else { 0.35 };
    let ki_eff = if creep_ok {
        p.ki_base * m3_boost * chi_calm * ep2_calm * guard.bw_scale / (1.0 + 12.0 * vt_mag + 8.0 * guard.ep2_kappa)
    } else { 0.0 };
    let calm_w = chi_calm * ep2_calm;
    let g_int = 0.78 + 0.216 * calm_w + 0.002 * calm_w * guard.abf_index.min(1.0) * guard.sigma_quiet;
    let (int_decay, int_dt_eff) = zoh_decay(g_int, dt_nd);

    let ep_n = err_p[0].hypot(err_p[1]);
    let ep_sc = if ep_n > 1e-9 { (0.55 * (ep_n / 0.55).tanh()) / ep_n } else { 1.0 };
    let int_scale = 1.0 - 0.85 * guard.l2_excess;
    let u_base = [
        guard.kp_safe_nd * (ep_sc * err_p[0]) + guard.lambda_a * (guard.kd_safe_nd + kd_q + ff_sc) * tgt_vel_t[0],
        guard.kp_safe_nd * (ep_sc * err_p[1]) + guard.lambda_a * (guard.kd_safe_nd + kd_q + ff_sc) * tgt_vel_t[1],
    ];
    let i_pred = [
        int_decay * err_int_nd[0] + ki_eff * err_p[0] * int_dt_eff,
        int_decay * err_int_nd[1] + ki_eff * err_p[1] * int_dt_eff,
    ];
    let u_trial = [u_base[0] + int_scale * i_pred[0], u_base[1] + int_scale * i_pred[1]];
    let r_phys = mu_hat * meas_fn.max(0.012);
    let r_aw = guard.ft_cap_safe_nd.min(1.25 * r_phys + 0.012) * (0.25 + 0.75 * chi_calm);
    let a_aw = ema_alpha_dt(0.35, dt_nd);
    let s_cone = r_aw / u_trial[0].hypot(u_trial[1]).max(r_aw).max(1e-12);
    let i_aw = [i_pred[0] + a_aw * (s_cone - 1.0) * u_trial[0], i_pred[1] + a_aw * (s_cone - 1.0) * u_trial[1]];
    let r_int = ((0.45 * r_phys + 0.012) * (0.15 + 0.85 * chi_calm)).min(0.08);
    let s_int = r_int / i_aw[0].hypot(i_aw[1]).max(r_int).max(1e-12);
    *err_int_nd = [i_aw[0] * s_int, i_aw[1] * s_int];
    [u_base[0] + int_scale * err_int_nd[0], u_base[1] + int_scale * err_int_nd[1]]
}
