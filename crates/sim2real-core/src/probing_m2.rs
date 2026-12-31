//! Mod 6b: M2 Continuous Joseph-Form Kalman + Value-of-Information (VoI) Micro-Prober.
//! 2-step signed persistence NIS, rigid-contact range [0.01, 48.0], & refractory burst re-arming.

use crate::params::CalibratedParams;
use core::f64::consts::{FRAC_PI_2, TAU};

#[derive(Debug, Clone, Copy)]
pub struct MicroProberM2 {
    active: bool, steps_probed: usize, cooldown: usize, prev_innov: f64,
    theta_hat: f64, p_var: f64, prev_fn: f64, prev_indent: f64, df_ema: f64,
    z1_re: f64, z1_im: f64, z2_re: f64, z2_im: f64,
    coh_xy: f64, coh_xx: f64, coh_yy: f64,
    stiff_est_nd: f64, alpha_visc_est: f64, kk_residual: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ProbingM2Out {
    pub active: bool, pub dither_fn_nd: f64, pub stiff_est_nd: f64,
    pub alpha_visc_est: f64, pub kk_plasticity_delta: f64,
    pub safe_fn_ceiling_nd: f64, pub p_frag: f64, pub voi: f64, pub eta_cert: f64,
}

impl MicroProberM2 {
    pub const fn new() -> Self {
        Self {
            active: false, steps_probed: 0, cooldown: 0, prev_innov: 0.0,
            theta_hat: 0.0, p_var: 1.0, prev_fn: 0.0, prev_indent: 0.0, df_ema: 0.0,
            z1_re: 0.0, z1_im: 0.0, z2_re: 0.0, z2_im: 0.0,
            coh_xy: 0.0, coh_xx: 0.0, coh_yy: 0.0,
            stiff_est_nd: 1.0, alpha_visc_est: 0.35, kk_residual: 0.0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self, enabled: bool, indent_nd: f64, meas_fn_nd: f64,
        vel_t_mag_nd: f64, chi_pre: f64, yield_idx: f64, tank_margin_nd: f64, p: &CalibratedParams,
    ) -> ProbingM2Out {
        let (df, dd) = (meas_fn_nd - self.prev_fn, indent_nd - self.prev_indent);
        let mut jump_w = 0.0_f64;
        // 1) Continuous Joseph-Form Kalman in theta = ln(k) with 2-step signed persistence NIS!
        if enabled && indent_nd > p.m2_indent_gate && meas_fn_nd > 0.0004 {
            let y_t = (meas_fn_nd / (4.0 * indent_nd.powf(1.5))).clamp(0.01, 48.0).ln();
            let r_t = (0.0005 / meas_fn_nd.max(0.001)).powi(2) + 0.04;
            let innov = y_t - self.theta_hat;
            let innov_p = if innov * self.prev_innov > 0.0 { innov.abs().min(self.prev_innov.abs()) } else { 0.0 };
            let nis_p = (innov_p * innov_p) / (self.p_var + r_t).max(1e-9);
            jump_w = ((nis_p - 6.63) / 4.0).clamp(0.0, 1.0);
            self.prev_innov = innov;
            let p_pred = (self.p_var + 1e-4 + jump_w * (0.35 * nis_p).min(1.5)).min(2.0);
            let r_robust = r_t * (1.0 + innov * innov / 0.24);
            let r_eff = r_robust * (1.0 - jump_w) + r_t * jump_w;
            let k_gain = p_pred / (p_pred + r_eff).max(1e-12);
            self.theta_hat = (self.theta_hat + k_gain * innov).clamp(-4.8, 3.9);
            let omk = 1.0 - k_gain;
            self.p_var = (omk * omk * p_pred + k_gain * k_gain * r_eff).clamp(1e-6, 4.0);
        }
        (self.prev_fn, self.prev_indent) = (meas_fn_nd, indent_nd);

        let k_hat = self.theta_hat.exp();
        let k_lcb = (self.theta_hat - 1.645 * self.p_var.sqrt()).exp();
        self.stiff_est_nd = k_hat;

        // 2) Value-of-Information (VoI) Gate + refractory burst re-arming!
        let logit = (1.702 * (self.theta_hat - p.p_frag_mid.ln()) / (self.p_var + 1e-6).sqrt()).clamp(-30.0, 30.0);
        let p_frag = 1.0 / (1.0 + logit.exp());
        let voi = 4.0 * p_frag * (1.0 - p_frag) * 0.5 * (1.0 + self.p_var / 0.03).ln() - 0.035;

        let coh_sq = (self.coh_xy * self.coh_xy) / (self.coh_xx * self.coh_yy + 1e-18);
        let low_coh = self.steps_probed >= 8 && coh_sq < 0.04;
        if !self.active { self.cooldown = self.cooldown.saturating_add(1); }
        if self.steps_probed >= 10 && !low_coh && ((jump_w > 0.5 && voi > 0.01) || (self.cooldown >= 150 && voi > 0.03)) {
            (self.steps_probed, self.cooldown, self.df_ema) = (0, 0, 0.0);
            (self.z1_re, self.z1_im, self.z2_re, self.z2_im) = (0.0, 0.0, 0.0, 0.0);
            (self.coh_xy, self.coh_xx, self.coh_yy) = (0.0, 0.0, 0.0);
        }
        let abort = tank_margin_nd <= 0.002 || vel_t_mag_nd > 0.08 || low_coh;
        self.active = enabled && !abort && voi > 0.0 && self.steps_probed < 10
            && yield_idx < 0.15 && chi_pre <= 0.36;

        // 3) Normal-only VoI dither + AC-detrended normalized Kramers-Kronig residual!
        let mut dither_fn = 0.0;
        if self.active {
            let t = self.steps_probed as f64;
            let (w1, w2) = (TAU * 0.08, TAU * 0.24);
            let s_star = (0.0025 * (1.0 - chi_pre).max(0.0) * (1.0 - yield_idx).max(0.0) * voi.max(0.0).sqrt())
                .min(0.45 * tank_margin_nd.max(0.0));
            dither_fn = s_star * (0.65 * (w1 * t).sin() + 0.35 * (w2 * t).sin());
            self.df_ema += 0.25 * (df - self.df_ema);
            let df_ac = df - self.df_ema;
            (self.z1_re, self.z1_im) = (self.z1_re + df_ac * (w1 * t).sin(), self.z1_im + df_ac * (w1 * t).cos());
            (self.z2_re, self.z2_im) = (self.z2_re + df_ac * (w2 * t).sin(), self.z2_im + df_ac * (w2 * t).cos());
            (self.coh_xy, self.coh_xx, self.coh_yy) = (self.coh_xy + df_ac * dd, self.coh_xx + dd * dd, self.coh_yy + df_ac * df_ac);
            self.steps_probed += 1;

            let arg1 = self.z1_im.abs().atan2(self.z1_re.abs().max(1e-9));
            self.alpha_visc_est = (arg1 / FRAC_PI_2).clamp(0.05, 0.92);
            let (mag1, mag2) = (self.z1_re.hypot(self.z1_im).max(1e-9), self.z2_re.hypot(self.z2_im).max(1e-9));
            let slope_kk = (((mag2 / 0.35) / (mag1 / 0.65)).ln() / (w2 / w1).ln()).clamp(-1.0, 1.5);
            self.kk_residual = (self.alpha_visc_est - slope_kk.abs()).abs().clamp(0.0, 1.0);
        }

        // 4) Equivalent von-Mises LCB ceiling before single 0.86*vm_factor conversion in L1!
        let kk_pen = if self.steps_probed >= 4 { (1.0 - 0.14 * self.kk_residual).clamp(0.86, 1.0) } else { 1.0 };
        let eta_cert = 1.0 / (1.0 + 10.0 * self.p_var);
        let m2_fl = 0.044 + (0.0475 - 0.044) * eta_cert;
        let base = (m2_fl + (0.334 - m2_fl) * (1.0 - p_frag).powi(2))
            * (k_lcb / 0.38).clamp(0.20, 4.0).powf(0.16) * kk_pen;
        let act_w = if self.active { (voi / 0.02).clamp(0.0, 1.0) } else { 0.0 };
        let safe_fn_ceiling_nd = if !enabled { 0.30 }
            else { base * (1.0 - act_w) + base.min(0.044) * act_w }.clamp(0.040, 0.36);

        ProbingM2Out {
            active: self.active, dither_fn_nd: dither_fn, stiff_est_nd: self.stiff_est_nd,
            alpha_visc_est: self.alpha_visc_est, kk_plasticity_delta: self.kk_residual,
            safe_fn_ceiling_nd, p_frag, voi, eta_cert,
        }
    }
}

impl Default for MicroProberM2 { fn default() -> Self { Self::new() } }
