//! 4-wide 2-pass post-cone passivity & energy-tank certification helper for `simd_kernel.rs`.
use crate::simd_math::{proj_disk2_4, BatchConst, F64x4};

/// Certifies 4 contact lanes with orthogonal passive projection, energy tank scaling, and post-cone passivity.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn passivity_cert4(
    bc: &BatchConst, act: F64x4, dt: F64x4, vx: F64x4, vy: F64x4, vn: F64x4,
    fn_raw: F64x4, ft_cap: F64x4, up_x: F64x4, up_y: F64x4, ua_x: F64x4, ua_y: F64x4,
    sgn_x: F64x4, tk: &mut F64x4,
) -> (F64x4, F64x4, F64x4, F64x4, f64) {
    let (up_lx, up_ly) = proj_disk2_4(up_x, up_y, ft_cap);
    let (mut raw_x, mut raw_y, mut sc_t, mut upc_x, mut upc_y) = ([0.0; 4], [0.0; 4], [1.0; 4], up_lx, up_ly);
    let (mut p_lk, mut base_av, mut p_r1, mut p_na) = ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]);
    for k in 0..4 {
        let (p_raw, vt_sq) = (up_lx[k] * vx[k] + up_ly[k] * vy[k], vx[k] * vx[k] + vy[k] * vy[k]);
        if bc.en_m6 > 0.5 && p_raw > 0.0 {
            if vt_sq > 1e-14 {
                let sp = p_raw / vt_sq;
                (upc_x[k], upc_y[k]) = (up_lx[k] - sp * vx[k], up_ly[k] - sp * vy[k]);
            } else { (upc_x[k], upc_y[k]) = (0.0, 0.0); }
        } else { p_lk[k] = p_raw.max(0.0); }
        (p_r1[k], p_na[k]) = ((-(upc_x[k] * vx[k] + upc_y[k] * vy[k])).max(0.0), (-fn_raw[k] * vn[k]).max(0.0) * 0.85);
        base_av[k] = (tk[k] - bc.tank_min).max(0.0) + (p_r1[k] + p_na[k]) * dt[k];
        let need = ((ua_x[k] * vx[k] + ua_y[k] * vy[k]).max(0.0) + (fn_raw[k] * vn[k]).max(0.0)) * dt[k];
        if bc.en_m6 > 0.5 && need + p_lk[k] * dt[k] > base_av[k] && need > 1e-16 {
            sc_t[k] = (((base_av[k] - p_lk[k] * dt[k]).max(0.0) / need).clamp(0.0, 1.0) * (1.0 - 1e-12)).max(0.0);
        }
        (raw_x[k], raw_y[k]) = (upc_x[k] + sc_t[k] * ua_x[k], upc_y[k] + sc_t[k] * ua_y[k]);
    }
    let (mut cx_t, mut cy_t) = proj_disk2_4(raw_x, raw_y, ft_cap);
    let (mut out_fn, mut out_tx, mut out_ty, mut out_sgn, mut pv_sum) = ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], 0.0_f64);
    for k in 0..4 {
        let mut cfn = if fn_raw[k] * vn[k] > 0.0 { sc_t[k] * fn_raw[k] } else { fn_raw[k] };
        let (uxr, uyr) = (cx_t[k] - upc_x[k], cy_t[k] - upc_y[k]);
        let (p_ar, p_nr) = (uxr * vx[k] + uyr * vy[k], if fn_raw[k] * vn[k] > 0.0 { (cfn * vn[k]).max(0.0) } else { 0.0 });
        let (p_ap, p_r2) = (p_ar.max(0.0), (-p_ar).max(0.0) * 0.50);
        let (av_e, p_need) = (base_av[k] + p_r2 * dt[k], (p_ap + p_nr) * dt[k]);
        let p_b = (av_e - p_lk[k] * dt[k]).max(0.0);
        let beta = if bc.en_m6 > 0.5 && p_need > p_b && p_need > 1e-16 { ((p_b / p_need).clamp(0.0, 1.0) * (1.0 - 1e-12)).max(0.0) } else { 1.0 };
        if beta < 1.0 {
            (cx_t[k], cy_t[k]) = (upc_x[k] + beta * uxr, upc_y[k] + beta * uyr);
            if fn_raw[k] * vn[k] > 0.0 { cfn *= beta; }
        }
        let r_inj = (beta * (p_ap + p_nr) + p_lk[k]) * dt[k];
        if act[k] > 0.5 {
            pv_sum += (r_inj - av_e - 1e-14).max(0.0) * bc.e_ref;
            let ntk = tk[k] + (p_r1[k] + p_na[k] + p_r2) * dt[k] - r_inj;
            tk[k] = if bc.en_m6 > 0.5 { ntk.clamp(bc.tank_min, bc.tank_max) } else { ntk.max(0.0) };
            (out_fn[k], out_tx[k], out_ty[k]) = (cfn.clamp(0.0, 0.30) * bc.f_ref, cx_t[k] * bc.f_ref, cy_t[k] * bc.f_ref);
            out_sgn[k] = sgn_x[k] * out_fn[k];
        }
    }
    (out_fn, out_tx, out_ty, out_sgn, pv_sum)
}
