//! Calibration-Invariant Cattaneo-Mindlin FA-I / FA-II Precursor (M1 helper).
//! Scale-covariant median-of-3 psi_rim + Robbins-Monro lock + DC-bias-free FA-I/FA-II surge.

use crate::step_io::{ema_alpha_dt, zoh_decay};

#[derive(Debug, Clone, Copy)]
pub struct TactilePrecursor {
    psi_hist: [f64; 3],
    prev_psi_med: f64,
    psi_base: f64,
    i_spec_base: f64,
    drop_med_ema: f64,
    drop_mad_ema: f64,
    cusum_s: f64,
    cn_peak: f64,
    cs_peak: f64,
    dcs_hist: [f64; 3],
    dcs_base: f64,
    dcs_peak: f64,
    time_nd: f64,
    steps: usize,
}

impl TactilePrecursor {
    pub const fn new() -> Self {
        Self {
            psi_hist: [0.0; 3], prev_psi_med: 0.0, psi_base: 0.0, i_spec_base: 0.05,
            drop_med_ema: 0.0, drop_mad_ema: 0.012, cusum_s: 0.0,
            cn_peak: 0.0, cs_peak: 0.0, dcs_hist: [0.0; 3], dcs_base: 0.0,
            dcs_peak: 0.0, time_nd: 0.0, steps: 0,
        }
    }

    #[inline]
    fn median3(a: f64, b: f64, c: f64) -> f64 {
        let lo = a.min(b);
        let hi = a.max(b);
        c.clamp(lo, hi)
    }

    /// Scalar compatibility wrapper delegating to `update_vec` with `d_cs = 0.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn update(&mut self, cn: f64, cs: f64, edge_ratio: f64, i_spec: f64, dt_nd: f64, decay: f64, cusum_k: f64) -> f64 {
        self.update_vec(cn, cs, 0.0, edge_ratio, i_spec, dt_nd, decay, cusum_k)
    }

    /// Update scale-covariant FA-I / FA-II rim precursor + DC-bias-free shear surge channel.
    #[allow(clippy::too_many_arguments)]
    pub fn update_vec(
        &mut self, cn: f64, cs: f64, d_cs: f64, edge_ratio: f64, i_spec: f64,
        dt_nd: f64, decay: f64, cusum_k: f64,
    ) -> f64 {
        let dt = dt_nd.max(1e-6);
        let i_s = if i_spec.is_finite() { i_spec.clamp(0.0, 1e12) } else { 0.0 };
        self.cn_peak = self.cn_peak.max(cn);
        self.cs_peak = self.cs_peak.max(cs);
        let eps_n = (1e-9 * self.cn_peak).max(1e-300);
        let eps_s = (1e-9 * self.cs_peak).max(1e-300);
        let er = edge_ratio.clamp(0.0, 0.99);
        let q_cm = (1.0 - (1.0 - er).powi(3)).clamp(0.16, 1.0);
        let psi_rim = ((cs + eps_s) / (cn + eps_n)).ln() - (q_cm + 1e-12).ln();
        let d_cs_rate = d_cs.abs() / dt.max(0.1);
        self.dcs_peak = self.dcs_peak.max(d_cs_rate);

        if self.steps == 0 {
            self.psi_hist = [psi_rim; 3];
            self.prev_psi_med = psi_rim;
            self.psi_base = psi_rim;
            self.i_spec_base = i_s.clamp(1e-6, 1e12);
            self.dcs_hist = [d_cs_rate; 3];
            self.dcs_base = d_cs_rate;
            self.time_nd = dt;
            self.steps = 1;
            return 0.0;
        }
        self.psi_hist = [psi_rim, self.psi_hist[0], self.psi_hist[1]];
        let psi_med = Self::median3(self.psi_hist[0], self.psi_hist[1], self.psi_hist[2]);
        self.dcs_hist = [d_cs_rate, self.dcs_hist[0], self.dcs_hist[1]];
        let dcs_med = Self::median3(self.dcs_hist[0], self.dcs_hist[1], self.dcs_hist[2]);

        let w_er = ((er - 0.06) / 0.06).clamp(0.0, 1.0);
        let d_drop = ((self.prev_psi_med - psi_med) * w_er / dt.max(0.1)).clamp(-0.08, 0.15);
        self.prev_psi_med = psi_med;
        let scale_mad = (1.4826 * self.drop_mad_ema).max(0.016);
        let z_t = (d_drop - self.drop_med_ema) / scale_mad;
        let (dec, gain) = zoh_decay(decay, dt);
        self.cusum_s = (dec * self.cusum_s + (z_t - cusum_k).max(0.0) * gain).clamp(0.0, 24.0);

        let w_q = (1.0 - self.cusum_s / 1.4).clamp(0.0, 1.0);
        let rm_gain = (1.0 / (self.steps as f64 + 1.0)).clamp(0.004, 0.25);
        let up_w = 0.5 + 0.5 * ((psi_med - self.psi_base) / 0.02).tanh();
        let psi_rate = rm_gain + up_w * (0.12 - rm_gain);
        let a_psi = w_q * w_er * ema_alpha_dt(if self.time_nd < 25.0 { psi_rate.max(0.15) } else { psi_rate }, dt);
        let a_base = w_q * ema_alpha_dt(if self.time_nd < 25.0 { rm_gain.max(0.15) } else { rm_gain }, dt);
        self.psi_base += a_psi * (psi_med - self.psi_base);
        self.i_spec_base += a_base * (i_s.clamp(1e-6, 1e12) - self.i_spec_base);
        let a_dcs = w_q * ema_alpha_dt(rm_gain.max(0.02), dt);
        self.dcs_base += a_dcs * (dcs_med - self.dcs_base);
        let a_drop = ema_alpha_dt(0.08, dt) * w_q;
        self.drop_med_ema += a_drop * (d_drop - self.drop_med_ema);
        self.drop_mad_ema += a_drop * ((d_drop - self.drop_med_ema).abs() - self.drop_mad_ema);
        self.time_nd += dt;
        self.steps += 1;

        let d_mu_rel = 1.0 - (-(self.psi_base - psi_med).max(0.0)).exp();
        let q_fa1 = self.cusum_s / (self.cusum_s + 2.8);
        let d_ln_i = ((i_s + 1e-6) / (self.i_spec_base + 1e-6)).ln().max(0.0);
        let q_fa2 = d_ln_i / (d_ln_i + 0.45);
        let w_warm = ((self.steps as f64 - 2.0) / 6.0).clamp(0.0, 1.0);
        let gate = w_warm * ((d_mu_rel - 0.11) / 0.06).clamp(0.0, 1.0)
            * ((self.cusum_s - 1.10) / 0.8).clamp(0.0, 1.0) * w_er;
        let chi_rim = gate * (0.45 * d_mu_rel + 0.40 * q_fa1 + 0.15 * q_fa2).min(0.995);

        // DC-bias-free FA-I/FA-II shear surge channel for uncalibrated multi-taxel arrays.
        let eps_dcs = (1e-6 * self.dcs_peak).max(1e-300);
        let vib_ratio = ((dcs_med - self.dcs_base) / (self.dcs_base + eps_dcs)).max(0.0);
        let q_vib = ((vib_ratio - 1.5) / 2.5).clamp(0.0, 1.0) * ((d_ln_i - 0.75) / 0.75).clamp(0.0, 1.0);
        let chi_vib = w_warm * w_er * q_vib * (0.55 * q_fa2 + 0.45 * (vib_ratio / (vib_ratio + 3.0)));
        chi_rim.max(chi_vib).min(0.995)
    }
}

impl Default for TactilePrecursor { fn default() -> Self { Self::new() } }
