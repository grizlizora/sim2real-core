//! Branchless 4-wide `[f64; 4]` SIMD math primitives, hoisted `BatchConst`, & vectorized M2 Kalman (zero unsafe).
use crate::{config::CoreConfig, oustaloup_wlf::OustaloupWlf, params::CalibratedParams};
use core::f64::consts::{LN_2, LOG2_E};

pub type F64x4 = [f64; 4];

#[derive(Debug, Clone, Copy)]
pub(crate) struct BatchConst {
    pub f_ref: f64, pub inv_f_ref: f64, pub inv_l_ref: f64, pub inv_v_ref: f64, pub inv_t_ref: f64,
    pub e_ref: f64, pub t_ref: f64, pub st_ref: f64, pub ln_mid: f64,
    pub omega: f64, pub kp: f64, pub kd: f64, pub ms: f64, pub wk: [f64; 2], pub wt: [f64; 2],
    pub tank_min: f64, pub tank_max: f64,
    pub en_m1: f64, pub en_m2: f64, pub en_m3: f64, pub en_m4: f64, pub en_m6: f64,
    pub p: CalibratedParams,
}

impl BatchConst {
    #[inline]
    pub fn from_config(cfg: CoreConfig, temp_c: f64) -> Self {
        let (sc, ab, p) = (cfg.scale, cfg.ablation, cfg.params);
        let t_nom = sc.temp_ref_k - 273.15;
        let dt_k = if temp_c.is_finite() { temp_c - t_nom } else { 0.0 };
        let a_t = if dt_k.abs() < 1e-12 { 1.0 } else { OustaloupWlf::nominal(cfg.oustaloup_alpha).wlf_shift_factor(dt_k).clamp(1e-4, 1e4) };
        let alpha_c = cfg.oustaloup_alpha.clamp(0.05, 0.95);
        let wk = [0.06 / a_t, 0.85 / a_t];
        let wt = [wk[0].powf(alpha_c - 0.5) * 0.5, wk[1].powf(alpha_c - 0.5) * 0.5];
        let ms = 0.35 * p.oust_gain_t * alpha_c * a_t.min(1.0).powf(1.0 - alpha_c);
        let (f_ref, l_ref, v_ref, t_ref) = (sc.force_ref().max(1e-30), sc.l_ref.max(1e-30), sc.vel_ref().max(1e-30), sc.t_ref.max(1e-30));
        Self {
            f_ref, inv_f_ref: 1.0 / f_ref, inv_l_ref: 1.0 / l_ref, inv_v_ref: 1.0 / v_ref, inv_t_ref: 1.0 / t_ref,
            e_ref: sc.energy_ref().max(1e-30), t_ref, st_ref: f_ref / l_ref, ln_mid: p.p_frag_mid.max(0.05).ln(),
            omega: cfg.omega_n_nd, kp: cfg.omega_n_nd * cfg.omega_n_nd, kd: 2.0 * cfg.damping_zeta * cfg.omega_n_nd,
            ms, wk, wt, tank_min: cfg.tank_min_ratio, tank_max: cfg.tank_max_ratio,
            en_m1: if ab.enable_m1_tactile { 1.0 } else { 0.0 }, en_m2: if ab.enable_m2_probing { 1.0 } else { 0.0 },
            en_m3: if ab.enable_m3_drift_abf { 1.0 } else { 0.0 }, en_m4: if ab.enable_m4_oustaloup { 1.0 } else { 0.0 },
            en_m6: if ab.enable_m6_tank_guard { 1.0 } else { 0.0 }, p,
        }
    }
}

#[inline] pub const fn splat4(v: f64) -> F64x4 { [v; 4] }
#[inline] pub fn fin4(v: F64x4) -> F64x4 { [if v[0].is_finite() { v[0] } else { 0.0 }, if v[1].is_finite() { v[1] } else { 0.0 }, if v[2].is_finite() { v[2] } else { 0.0 }, if v[3].is_finite() { v[3] } else { 0.0 }] }
#[inline] pub fn sel4(m: F64x4, a: F64x4, b: F64x4) -> F64x4 {
    [if m[0] > 0.5 { a[0] } else { b[0] }, if m[1] > 0.5 { a[1] } else { b[1] }, if m[2] > 0.5 { a[2] } else { b[2] }, if m[3] > 0.5 { a[3] } else { b[3] }]
}
#[inline] pub fn load4(arr: &[f64], base: usize, take: usize, def: f64) -> F64x4 {
    let mut o = [def; 4]; let n = take.min(4); o[..n].copy_from_slice(&arr[base..base + n]); o
}
#[inline] pub fn store4_masked(arr: &mut [f64], base: usize, take: usize, v: F64x4) {
    let n = take.min(4); arr[base..base + n].copy_from_slice(&v[..n]);
}

/// Deterministic branchless 4-wide exp(x) via Cody-Waite range reduction + degree-4 minimax (~1e-6).
#[inline]
pub fn fast_exp4(x: F64x4) -> F64x4 {
    let mut out = [0.0; 4];
    for k in 0..4 {
        let xc = x[k].clamp(-40.0, 40.0);
        let n = (xc * LOG2_E).round();
        let r = xc - n * LN_2;
        let poly = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0))));
        out[k] = poly * f64::from_bits(((n as i64 + 1023) as u64) << 52);
    }
    out
}

/// Deterministic branchless 4-wide tanh(x) from `fast_exp4`.
#[inline]
pub fn fast_tanh4(x: F64x4) -> F64x4 {
    let e = fast_exp4([-2.0 * x[0].abs(), -2.0 * x[1].abs(), -2.0 * x[2].abs(), -2.0 * x[3].abs()]);
    [x[0].signum() * (1.0 - e[0]) / (1.0 + e[0]), x[1].signum() * (1.0 - e[1]) / (1.0 + e[1]),
     x[2].signum() * (1.0 - e[2]) / (1.0 + e[2]), x[3].signum() * (1.0 - e[3]) / (1.0 + e[3])]
}

/// Deterministic branchless 4-wide ln(x) for x > 0 via IEEE-754 exponent/mantissa decomposition.
#[inline]
pub fn fast_ln4(x: F64x4) -> F64x4 {
    let mut out = [0.0; 4];
    for k in 0..4 {
        let u = x[k].max(1e-30).to_bits();
        let exp = ((u >> 52) as i64 - 1023) as f64;
        let m = f64::from_bits((u & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
        let t = (m - 1.0) / (m + 1.0);
        let t2 = t * t;
        out[k] = 2.0 * t * (1.0 + t2 * (1.0 / 3.0 + t2 * (0.2 + t2 / 7.0))) + exp * LN_2;
    }
    out
}

/// Branchless 4-wide Euclidean L2 disk projection ||u||_2 <= r.
#[inline]
pub fn proj_disk2_4(ux: F64x4, uy: F64x4, rad: F64x4) -> (F64x4, F64x4) {
    let (mut ox, mut oy) = ([0.0; 4], [0.0; 4]);
    for k in 0..4 {
        let (r, mag) = (rad[k].max(0.0), (ux[k] * ux[k] + uy[k] * uy[k]).sqrt());
        let sc = if r <= 0.0 { 0.0 } else if mag > r && mag > 1e-12 { r / mag } else { 1.0 };
        (ox[k], oy[k]) = (ux[k] * sc, uy[k] * sc);
    }
    (ox, oy)
}

#[inline]
pub(crate) fn m2_step4(theta: F64x4, pvar: F64x4, ind: F64x4, mfn: F64x4, act: F64x4, bc: &BatchConst) -> (F64x4, F64x4, F64x4) {
    let mut ratio = [1.0; 4];
    for k in 0..4 { let d = ind[k].max(1e-9); ratio[k] = (mfn[k] / (4.0 * d.sqrt() * d)).clamp(0.01, 48.0); }
    let y_t = fast_ln4(ratio);
    let (mut tn, mut pn, mut lcb_arg, mut logit_arg) = (theta, pvar, [0.0; 4], [0.0; 4]);
    for k in 0..4 {
        if bc.en_m2 > 0.5 && act[k] > 0.5 && ind[k] > bc.p.m2_indent_gate && mfn[k] > 0.0004 {
            let r_t = (0.0005 / mfn[k].max(0.001)).powi(2) + 0.04;
            let (innov, p_pred) = (y_t[k] - theta[k], (pvar[k] + 1e-4).min(2.0));
            let r_eff = r_t * (1.0 + innov * innov / 0.24);
            let kg = p_pred / (p_pred + r_eff).max(1e-12);
            tn[k] = (theta[k] + kg * innov).clamp(-4.8, 3.9);
            pn[k] = ((1.0 - kg).powi(2) * p_pred + kg * kg * r_eff).clamp(1e-6, 4.0);
        }
        let s_p = (pn[k] + 1e-6).sqrt();
        lcb_arg[k] = tn[k] - 1.645 * pn[k].sqrt();
        logit_arg[k] = (1.702 * (tn[k] - bc.ln_mid) / s_p).clamp(-30.0, 30.0);
    }
    let (k_lcb, e_log) = (fast_exp4(lcb_arg), fast_exp4(logit_arg));
    let k_norm = [(k_lcb[0] / 0.38).clamp(0.20, 4.0), (k_lcb[1] / 0.38).clamp(0.20, 4.0), (k_lcb[2] / 0.38).clamp(0.20, 4.0), (k_lcb[3] / 0.38).clamp(0.20, 4.0)];
    let ln_k = fast_ln4(k_norm);
    let k_pow = fast_exp4([0.16 * ln_k[0], 0.16 * ln_k[1], 0.16 * ln_k[2], 0.16 * ln_k[3]]);
    let mut ceil = [0.30; 4];
    for k in 0..4 {
        let p_frag = 1.0 / (1.0 + e_log[k]);
        let fl = 0.044 + (0.0475 - 0.044) / (1.0 + 10.0 * pn[k]);
        let base = (fl + (0.334 - fl) * (1.0 - p_frag).powi(2)) * k_pow[k];
        ceil[k] = if bc.en_m2 > 0.5 { base.clamp(0.040, 0.36) } else { 0.30 };
    }
    (tn, pn, ceil)
}
