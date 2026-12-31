//! Mod 6a: M1 Calibration-Invariant Vector Tactile Operator + 3D Plasticity Bridge.
//! Scale-covariant GL(3) Gram determinant, Cattaneo-Mindlin FA-I/FA-II precursor, & alpha_H.

use crate::{contracts::TactileSample, step_io::ema_alpha_dt, tactile_precursor::TactilePrecursor};

#[derive(Debug, Clone, Copy)]
pub struct TactileOperatorM1 {
    prev_c: [f64; 3], dc_hist: [[f64; 3]; 3], prev_gram_det: f64,
    gram_peak: f64, cn_peak: f64, cs_peak: f64, lf_peak: f64,
    prev_indent: f64, k_t_baseline: f64, alpha_h_baseline: f64, alpha_h_ema: f64,
    precursor: TactilePrecursor, steps: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TactileM1Out {
    pub contrast_n: f64, pub cross_ratio_delta: f64, pub gram_gl3_ratio: f64,
    pub chi_precursor: f64, pub alpha_hertz: f64, pub yield_index: f64, pub delta_psi_damage: f64,
}

impl TactileOperatorM1 {
    pub const fn new() -> Self {
        Self {
            prev_c: [0.0; 3], dc_hist: [[0.0; 3]; 3], prev_gram_det: 0.0,
            gram_peak: 0.0, cn_peak: 0.0, cs_peak: 0.0, lf_peak: 0.0,
            prev_indent: 0.0, k_t_baseline: 0.0, alpha_h_baseline: 1.5, alpha_h_ema: 1.5,
            precursor: TactilePrecursor::new(), steps: 0,
        }
    }

    fn gram_det3(m: &[[f64; 3]; 3]) -> f64 {
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        det * det
    }

    pub fn update(&mut self, sample: &TactileSample, indent_nd: f64, du_t_mag_nd: f64) -> TactileM1Out {
        self.update_dt_params(sample, indent_nd, du_t_mag_nd, 1.0, 0.86, 1.20)
    }

    pub fn update_dt(&mut self, sample: &TactileSample, indent_nd: f64, du_t_mag_nd: f64, dt_nd: f64) -> TactileM1Out {
        self.update_dt_params(sample, indent_nd, du_t_mag_nd, dt_nd, 0.86, 1.20)
    }

    pub fn update_dt_params(&mut self, sample: &TactileSample, indent_nd: f64, du_t_mag_nd: f64, dt_nd: f64, cusum_decay: f64, cusum_k: f64) -> TactileM1Out {
        let (dt, c) = (dt_nd.max(1e-6), [sample.c_norm, sample.c_shear[0], sample.c_shear[1]]);
        let (cn, cs) = (c[0].abs(), c[1].hypot(c[2]));
        (self.cn_peak, self.cs_peak, self.lf_peak) = (self.cn_peak.max(cn), self.cs_peak.max(cs), self.lf_peak.max(sample.lf_energy.abs()));
        let (eps_n, eps_s, eps_lf) = ((1e-9 * self.cn_peak).max(1e-300), (1e-9 * self.cs_peak).max(1e-300), (1e-9 * self.lf_peak).max(1e-300));
        let i_spec = (sample.hf_energy.max(0.0) / (sample.lf_energy.max(0.0) + eps_lf)).clamp(0.0, 1e12);
        let dc = [c[0] - self.prev_c[0], c[1] - self.prev_c[1], c[2] - self.prev_c[2]];
        let d_cs = if self.steps > 0 { dc[1].hypot(dc[2]) } else { 0.0 };
        let chi_bio = self.precursor.update_vec(cn, cs, d_cs, sample.edge_ratio, i_spec, dt, cusum_decay, cusum_k);

        if self.steps == 0 {
            (self.prev_c, self.prev_indent, self.steps) = (c, indent_nd.max(1e-9), 1);
            return TactileM1Out { alpha_hertz: 1.5, gram_gl3_ratio: 1.0, chi_precursor: chi_bio, ..Default::default() };
        }
        self.dc_hist = [dc, self.dc_hist[0], self.dc_hist[1]];
        let g_det = Self::gram_det3(&self.dc_hist);
        self.gram_peak = self.gram_peak.max(g_det);
        let eps_g = (0.15 * self.gram_peak).max(1e-300);
        let gram_gl3_ratio = if self.steps >= 4 { ((g_det + eps_g) / (self.prev_gram_det + eps_g)).clamp(0.05, 20.0) } else { 1.0 };
        self.prev_gram_det = g_det;

        let (prev_cn, prev_cs) = (self.prev_c[0].abs(), self.prev_c[1].hypot(self.prev_c[2]));
        let contrast_n = (cn - prev_cn) / (cn + prev_cn + eps_n);
        let d_ln_cs = ((cs - prev_cs) / (prev_cs + eps_s)).ln_1p().clamp(-3.0, 3.0);
        let d_ln_cn = ((cn - prev_cn) / (prev_cn + eps_n)).ln_1p().clamp(-3.0, 3.0);
        let cross_ratio_delta = d_ln_cs - d_ln_cn;

        let eps_kt = (1e-12 * self.cs_peak).max(1e-300);
        let k_t_obs = (d_cs / (du_t_mag_nd.abs() + 1e-3)).max(eps_kt);
        if self.k_t_baseline <= eps_kt { self.k_t_baseline = k_t_obs; }
        else { self.k_t_baseline += ema_alpha_dt(if k_t_obs > self.k_t_baseline { 0.15 } else { 0.008 }, dt) * (k_t_obs - self.k_t_baseline); }
        let q_stiff = (1.0 - (k_t_obs / self.k_t_baseline.max(eps_kt)).clamp(0.0, 1.0).powi(3)).clamp(0.0, 0.99);
        let (q_spatial, q_spec, ln_g) = (sample.edge_ratio.clamp(0.0, 0.99), (i_spec / (i_spec + 0.45)).clamp(0.0, 0.99), gram_gl3_ratio.ln());
        let q_mob = (cross_ratio_delta.max(0.0) * 0.35 + (-contrast_n).max(0.0) * 0.45 + ((ln_g * ln_g + 1e-4).sqrt() - 1e-2) * 0.03).clamp(0.0, 0.99);
        let chi_precursor = (0.08 * q_stiff + 0.52 * q_spatial * q_spatial + 0.34 * q_spec + 0.06 * q_mob).clamp(0.0, 0.995).max(chi_bio);

        let (ind_cur, ind_prev) = (indent_nd.max(1e-9), self.prev_indent.max(1e-9));
        let d_ln_ind = ((ind_cur - ind_prev) / ind_prev).ln_1p();
        let t_ind = ((d_ln_ind.abs() - 0.018) / 0.018).clamp(0.0, 1.0);
        let w_ind = t_ind * t_ind;
        if w_ind > 0.0 && cn > eps_n && prev_cn > eps_n {
            let alpha_inst = (d_ln_cn / d_ln_ind).clamp(0.5, 2.5);
            let a_ema = w_ind * ema_alpha_dt(if alpha_inst < self.alpha_h_ema { 0.12 } else { 0.06 }, dt);
            self.alpha_h_ema += a_ema * (alpha_inst - self.alpha_h_ema);
        }
        self.alpha_h_ema += ema_alpha_dt(0.025, dt) * (1.0 - w_ind) * (self.alpha_h_baseline - self.alpha_h_ema);
        let y_sub = ((self.alpha_h_ema - 1.56) / 0.28).clamp(0.0, 0.35);
        let yield_index = (1.0 - self.alpha_h_ema / self.alpha_h_baseline).max(y_sub).clamp(0.0, 1.0);
        let delta_psi_damage = if self.alpha_h_ema < self.alpha_h_baseline {
            let y_plast = (1.0 - self.alpha_h_ema / self.alpha_h_baseline).clamp(0.0, 1.0);
            if y_plast > 0.20 { 0.012 * (y_plast - 0.20) } else { 0.0 }
        } else { 0.0 };

        (self.prev_c, self.prev_indent, self.steps) = (c, indent_nd.max(1e-9), self.steps + 1);
        TactileM1Out { contrast_n, cross_ratio_delta, gram_gl3_ratio, chi_precursor, alpha_hertz: self.alpha_h_ema, yield_index, delta_psi_damage }
    }
}

impl Default for TactileOperatorM1 { fn default() -> Self { Self::new() } }
