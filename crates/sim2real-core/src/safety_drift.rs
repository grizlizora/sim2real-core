//! Mod 8: Command-Acc Phase-Lag Welford EP2 Guard, Natural-Frequency Fisher-Rao ZOH CUSUM,
//! Fenichel Slow-Fast Decomposition, & Lexicographic Cascade.

use crate::params::CalibratedParams;
use crate::safety_drift_aux::{eval_lex_cascade, update_flutter_lag_observer};
use crate::step_io::ema_alpha_dt;
use core::f64::consts::E;

#[derive(Debug, Clone, Copy)]
pub struct SafetyDriftGuard {
    anchor_stiff: f64, anchor_mu: f64, anchor_set: bool, settle_t_nd: f64,
    cusum_s: f64, prev_vel: [f64; 2], prev_acc: [f64; 2],
    acc_welford_n: f64, acc_welford_mean: f64, acc_welford_m2: f64,
    flutter_ema: f64, chi_slow: f64, kp_prev: f64, severe_time_nd: f64, last_forget_veto: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SafetyDriftOut {
    pub abf_index: f64, pub ep2_kappa: f64, pub bw_scale: f64, pub sigma_quiet: f64,
    pub kp_safe_nd: f64, pub kd_safe_nd: f64, pub kd_brake_nd: f64,
    pub fn_cmd_safe_nd: f64, pub frag_cap_nd: f64, pub vm_factor: f64,
    pub ft_cap_safe_nd: f64, pub l1_slack: f64, pub lambda_a: f64,
    pub l2_excess: f64, pub lex_level: u8, pub unrecoverable_retreat: bool, pub forget_veto: bool,
}

impl SafetyDriftGuard {
    pub const fn new() -> Self {
        Self {
            anchor_stiff: 1.0, anchor_mu: 0.55, anchor_set: false, settle_t_nd: 0.0,
            cusum_s: 0.0, prev_vel: [0.0; 2], prev_acc: [0.0; 2],
            acc_welford_n: 0.0, acc_welford_mean: 0.0, acc_welford_m2: 0.0,
            flutter_ema: 0.0, chi_slow: 0.0, kp_prev: 0.0, severe_time_nd: 0.0, last_forget_veto: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self, omega_n_nd: f64, zeta: f64, mu_hat: f64, stiff_hat_nd: f64,
        vt: [f64; 2], u_prev_t: [f64; 2], chi_pre: f64, yield_idx: f64, probe_fn_cap: f64, eta_cert: f64,
        probing_active: bool, tgt_fn_nd: f64, stribeck_slope: f64, semenov: f64,
        tank_e: f64, tank_min: f64, dt_nd: f64, dt_obs_nd: f64,
        enable_m3: bool, enable_m6: bool, p: &CalibratedParams,
    ) -> SafetyDriftOut {
        if self.kp_prev <= 0.0 { self.kp_prev = omega_n_nd * omega_n_nd; }
        self.settle_t_nd = (self.settle_t_nd + dt_nd).min(1e6);
        let t_settle = 3.5 / omega_n_nd.max(0.05);
        if !self.anchor_set || self.settle_t_nd < t_settle || (probing_active && self.settle_t_nd < 1.5 * t_settle) {
            (self.anchor_stiff, self.anchor_mu, self.anchor_set) = (stiff_hat_nd.max(0.05), mu_hat.max(0.10), true);
            self.cusum_s = 0.0;
        }
        let chi_calm_lag = ((0.36 - chi_pre) / 0.12).clamp(0.0, 1.0);
        if dt_obs_nd > 0.0 {
            self.last_forget_veto = update_flutter_lag_observer(
                &mut self.prev_vel, &mut self.prev_acc, &mut self.acc_welford_n,
                &mut self.acc_welford_mean, &mut self.acc_welford_m2, &mut self.flutter_ema,
                vt, u_prev_t, omega_n_nd, chi_calm_lag, dt_obs_nd,
            );
        }
        let d_fr = ((stiff_hat_nd.max(0.01) / self.anchor_stiff).ln().powi(2)
            + (mu_hat.max(0.05) / self.anchor_mu).ln().powi(2)).sqrt();
        let (l_allost, e_inv, z_c) = (d_fr.tanh(), 1.0 / E, omega_n_nd * dt_nd);
        let (dec_c, src_w) = ((-z_c).exp(), -(-z_c).exp_m1());
        self.cusum_s = (self.cusum_s * dec_c + src_w * (d_fr - e_inv).max(0.0)).clamp(0.0, E);
        let abf_index = if enable_m3 { (self.cusum_s / E).max(l_allost).tanh() } else { 0.0 };

        let mut bw_scale = if enable_m6 && self.flutter_ema > 0.14 {
            (1.0 / (1.0 + 2.8 * (self.flutter_ema - 0.14))).clamp(0.28, 1.0)
        } else { 1.0 };
        self.chi_slow += ema_alpha_dt(0.016, dt_nd) * (chi_pre - self.chi_slow);
        let d_stiff_w = ((self.anchor_stiff / stiff_hat_nd.max(0.01)).ln().max(0.0) / 0.5).tanh();
        let w_ds = abf_index * d_stiff_w / (1.0 + (vt[0].hypot(vt[1]) / 0.0125).powi(2));
        let chi_eff = (chi_pre - 0.90 * w_ds * chi_pre.min(self.chi_slow)).max(0.0);
        let yield_eff = yield_idx * (1.0 - 0.85 * w_ds);
        let sigma_quiet = (-(self.flutter_ema / 0.12).powi(2)).exp()
            * ((0.36 - chi_eff) / 0.16).clamp(0.0, 1.0) * ((0.30 - yield_eff) / 0.20).clamp(0.0, 1.0);
        let g_fr = if enable_m3 { (abf_index / 0.7616).clamp(0.0, 1.0) * (1.0 + 0.65 * ((d_fr - 0.5).max(0.0) / 2.5).tanh()) } else { 0.0 };
        let omega_tgt = omega_n_nd * bw_scale * (1.0 + p.omega_m3_boost * sigma_quiet * g_fr);
        let kp_tgt = omega_tgt * omega_tgt;
        let mut kp_nd = if kp_tgt <= self.kp_prev { kp_tgt } else { (self.kp_prev + omega_n_nd * omega_n_nd * dt_nd / 12.0).min(kp_tgt) };
        let kd_lag = 1.0 - 0.60 * chi_calm_lag * (1.0 - bw_scale);
        let mut kd_nd = (2.0 * zeta * kp_nd.sqrt() + 0.04 * stribeck_slope.min(0.25)) * kd_lag;
        let _ = eta_cert;

        if self.flutter_ema > 3.5 && semenov > 0.95 { self.severe_time_nd += dt_nd; } else { self.severe_time_nd = 0.0; }
        let unrecoverable = enable_m6 && (semenov > 1.25 || self.severe_time_nd > 40.0);
        if unrecoverable { bw_scale = 0.0; kp_nd = 0.0; kd_nd = 2.0 * zeta * omega_n_nd; }
        self.kp_prev = kp_nd;
        let lex = eval_lex_cascade(
            mu_hat, vt, chi_eff, yield_idx, probe_fn_cap, probing_active, tgt_fn_nd,
            semenov, tank_e, tank_min, self.flutter_ema, bw_scale, kd_nd, unrecoverable, enable_m6, p,
        );
        SafetyDriftOut {
            abf_index, ep2_kappa: self.flutter_ema, bw_scale, sigma_quiet,
            kp_safe_nd: kp_nd, kd_safe_nd: kd_nd, kd_brake_nd: lex.kd_brake_nd,
            fn_cmd_safe_nd: lex.fn_cmd, frag_cap_nd: lex.frag_cap, vm_factor: lex.vm_factor,
            ft_cap_safe_nd: lex.ft_cap, l1_slack: lex.l1_slack, lambda_a: lex.lambda_a,
            l2_excess: lex.l2_excess, lex_level: lex.lex_level,
            unrecoverable_retreat: unrecoverable, forget_veto: self.last_forget_veto,
        }
    }
}

impl Default for SafetyDriftGuard { fn default() -> Self { Self::new() } }
