//! Branchless 4-wide Passivity-Certified SIMD Physics Kernel (zero-copy slice, hoisted reciprocals).
use crate::contracts::ControlStepInput;
use crate::simd_batch::ContactBatchSoA;
use crate::simd_math::{fast_exp4, fast_tanh4, fin4, load4, m2_step4, sel4, splat4, store4_masked, BatchConst, F64x4};
use crate::simd_passivity::passivity_cert4;
use crate::step_io::{ema_alpha_dt, zoh_decay};

#[inline]
pub(crate) fn step_chunk4<const C: usize>(
    s: &mut ContactBatchSoA<C>, base: usize, chunk: &[ControlStepInput], bc: &BatchConst, cx: f64,
) -> (usize, bool, f64) {
    let take = chunk.len().min(4);
    let (mut dt, mut vxr, mut vyr, mut vn) = ([1.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]);
    let (mut epx, mut epy, mut tvx, mut tvy) = ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]);
    let (mut ind, mut mfn, mut mfx, mut mfy, mut tfn) = ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]);
    let (mut chi_in, mut act, mut sgn_x, mut cnt, mut any_lo) = ([0.0; 4], [0.0; 4], [1.0; 4], 0usize, false);

    for (k, inp) in chunk[..take].iter().enumerate() {
        let v_in = fin4([inp.indent_n, inp.meas_force_n, inp.meas_force_t[0], inp.meas_force_t[1]]);
        (ind[k], mfn[k], mfx[k], mfy[k]) = ((v_in[0] * bc.inv_l_ref).max(0.0), (v_in[1] * bc.inv_f_ref).max(0.0), v_in[2] * bc.inv_f_ref, v_in[3] * bc.inv_f_ref);
        if inp.contact_active != 0 && (ind[k] > 0.0 || mfn[k] > 0.0) { act[k] = 1.0; cnt += 1; } else { any_lo = true; }
        let dt_si = if inp.dt.is_finite() && inp.dt > 0.0 { inp.dt } else { bc.t_ref };
        dt[k] = (dt_si * bc.inv_t_ref).clamp(0.1, 10.0);
        let v_k = fin4([inp.vel_t[0], inp.vel_t[1], inp.vel_n, inp.target_force_n]);
        (vxr[k], vyr[k], vn[k], tfn[k]) = (v_k[0] * bc.inv_v_ref, v_k[1] * bc.inv_v_ref, v_k[2] * bc.inv_v_ref, (v_k[3] * bc.inv_f_ref).clamp(0.010, 0.30));
        let p_k = fin4([inp.pos_t[0], inp.pos_t[1], inp.target_pos_t[0], inp.target_pos_t[1]]);
        let tv_k = fin4([inp.target_vel_t[0], inp.target_vel_t[1], inp.tactile.edge_ratio, inp.tactile.hf_energy]);
        (epx[k], epy[k], tvx[k], tvy[k]) = ((p_k[2] - p_k[0]) * bc.inv_l_ref, (p_k[3] - p_k[1]) * bc.inv_l_ref, tv_k[0] * bc.inv_v_ref, tv_k[1] * bc.inv_v_ref);
        sgn_x[k] = if p_k[0] >= cx { 1.0 } else { -1.0 };
        let (er, hf) = (tv_k[2].clamp(0.0, 0.99), tv_k[3].max(0.0));
        let lf = if inp.tactile.lf_energy.is_finite() { inp.tactile.lf_energy.max(0.0) } else { 0.0 };
        let i_spec = (hf / lf.max(1e-12)).clamp(0.0, 1e12);
        chi_in[k] = bc.en_m1 * (0.52 * er * er + 0.34 * i_spec / (i_spec + 0.45)).clamp(0.0, 0.995);
    }

    let (mut vx, mut vy) = (load4(&s.vel_fx, base, take, 0.0), load4(&s.vel_fy, base, take, 0.0));
    let (mut mu, mut tk) = (load4(&s.mu_hat, base, take, bc.p.mu_prior), load4(&s.tank_nd, base, take, 0.55));
    let (mut pfn, mut chi) = (load4(&s.prev_fn, base, take, 0.024), load4(&s.chi_ema, base, take, 0.0));
    let (mut eix, mut eiy) = (load4(&s.err_int_x, base, take, 0.0), load4(&s.err_int_y, base, take, 0.0));
    let (pvn, pvx, pvy) = (load4(&s.prev_vn, base, take, 0.0), load4(&s.prev_vx, base, take, 0.0), load4(&s.prev_vy, base, take, 0.0));
    let (m2_th, m2_pv, m2_ceil) = m2_step4(load4(&s.m2_theta, base, take, 0.0), load4(&s.m2_pvar, base, take, 1.0), ind, mfn, act, bc);
    let stiff_out = fast_exp4(m2_th);

    let (mut mn, mut mtx, mut mty) = (splat4(0.0), splat4(0.0), splat4(0.0));
    for k in 0..4 {
        let av = ema_alpha_dt(0.82, dt[k]);
        if act[k] > 0.5 { vx[k] += av * (vxr[k] - vx[k]); vy[k] += av * (vyr[k] - vy[k]); }
    }
    for p in 0..2 {
        let (mut on, mut otx, mut oty) = (load4(&s.oust_n[p], base, take, 0.0), load4(&s.oust_t[p], base, take, 0.0), load4(&s.oust_t[2 + p], base, take, 0.0));
        let z4 = [bc.wk[p] * dt[0], bc.wk[p] * dt[1], bc.wk[p] * dt[2], bc.wk[p] * dt[3]];
        let r4 = fast_exp4([-z4[0], -z4[1], -z4[2], -z4[3]]);
        for k in 0..4 {
            let z = z4[k].max(1e-12);
            let phi1 = if z < 1e-4 { 1.0 - 0.5 * z + z * z / 6.0 } else { (1.0 - r4[k]) / z };
            let (bn, bp) = ((1.0 - phi1).max(0.0), (phi1 - r4[k]).max(0.0));
            let (na, xa, ya) = ((r4[k] * on[k] + bn * vn[k] + bp * pvn[k]).clamp(-50.0, 50.0),
                (r4[k] * otx[k] + bn * vx[k] + bp * pvx[k]).clamp(-50.0, 50.0), (r4[k] * oty[k] + bn * vy[k] + bp * pvy[k]).clamp(-50.0, 50.0));
            (on[k], otx[k], oty[k]) = if act[k] > 0.5 && bc.en_m4 > 0.5 { (na, xa, ya) } else { (on[k] * r4[k], otx[k] * r4[k], oty[k] * r4[k]) };
            let wm = bc.en_m4 * act[k] * bc.wt[p];
            (mn[k], mtx[k], mty[k]) = (mn[k] + wm * (vn[k] - on[k]), mtx[k] + wm * (vx[k] - otx[k]), mty[k] + wm * (vy[k] - oty[k]));
        }
        store4_masked(&mut s.oust_n[p], base, take, on);
        store4_masked(&mut s.oust_t[p], base, take, otx);
        store4_masked(&mut s.oust_t[2 + p], base, take, oty);
    }

    let (mut fn_raw, mut ft_cap, mut up_x, mut up_y, mut ua_x, mut ua_y) = ([0.0; 4], [0.055; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]);
    let chi_dec = fast_exp4([-dt[0] * 0.125, -dt[1] * 0.125, -dt[2] * 0.125, -dt[3] * 0.125]);
    let tv_mag: F64x4 = [(tvx[0] * tvx[0] + tvy[0] * tvy[0]).sqrt(), (tvx[1] * tvx[1] + tvy[1] * tvy[1]).sqrt(),
                         (tvx[2] * tvx[2] + tvy[2] * tvy[2]).sqrt(), (tvx[3] * tvx[3] + tvy[3] * tvy[3]).sqrt()];
    let tv_th = fast_tanh4([tv_mag[0] / 0.0012, tv_mag[1] / 0.0012, tv_mag[2] / 0.0012, tv_mag[3] / 0.0012]);

    for k in 0..4 {
        chi[k] = if act[k] > 0.5 { chi_in[k].max(chi[k] * chi_dec[k]) } else { chi[k] * chi_dec[k] };
        let l2_ex = if chi[k] > 0.36 { ((chi[k] - 0.36) / 0.56).clamp(0.0, 1.0) } else { 0.0 };
        let vt_mag = (vx[k] * vx[k] + vy[k] * vy[k]).sqrt();
        if act[k] > 0.5 && bc.en_m3 > 0.5 && vt_mag > 1e-6 {
            let f_par = (mfx[k] * vx[k] + mfy[k] * vy[k]) / vt_mag;
            if f_par > 0.0 {
                let eta_pe = (mfn[k] * mfn[k] / (mfn[k] * mfn[k] + 2.5e-5)) * (vt_mag / (vt_mag + bc.p.mu_pe_vref_scale * 0.008));
                let (dm, cs) = ((f_par / mfn[k].max(0.004)).clamp(0.08, 1.40) - mu[k], mu[k].max(0.25));
                let r1 = (eta_pe * bc.omega * (bc.p.mu_base_gain + 0.45 * chi[k])).min(0.5);
                mu[k] = (mu[k] + ema_alpha_dt(r1, dt[k]) * dm / (1.0 + (dm / cs).powi(2))).clamp(0.08, 1.40);
            }
        }
        let vm = (1.0 / (1.0 + 3.0 * mu[k].clamp(0.1, 1.2).powi(2)).sqrt()).clamp(0.42, 1.0);
        let (frag_cap, lam_a) = (m2_ceil[k] * 0.86 * vm, (1.0 - 0.38 * l2_ex).clamp(0.62, 1.0));
        let fn_cmd = (tfn[k] * (1.0 + bc.p.l2_fn_boost * l2_ex)).min(0.18).min(frag_cap).clamp(0.010, 0.30);
        let l1_sl = ((tfn[k] * (1.0 + bc.p.l2_fn_boost * l2_ex)).min(0.18) - frag_cap).max(0.0);
        let (fn_eff, vn_pos, ind_w) = (mfn[k].max(1e-6), vn[k].max(0.0), ((ind[k] - 0.012) / 0.008).clamp(0.0, 1.0));
        let amp = (1.0 + ind_w * 0.5 * vn_pos * vn_pos / (0.4 * fn_eff * ind[k] + 1e-5)).sqrt().min(1.8);
        let rho = ((fn_eff * amp).powi(2) + 3.0 * (mfx[k] * mfx[k] + mfy[k] * mfy[k])).sqrt() / ((frag_cap / vm.max(0.42)).max(0.06) + 1e-9);
        let fn_tgt = (fn_cmd * (1.0 - 0.08 * ind_w * (rho - 0.85).max(0.0)).clamp(0.85, 1.0) - 0.01 * vn_pos).clamp(0.010, 0.30);
        let aw = ((rho - 0.82) / 0.25).clamp(0.0, 1.0).max((l1_sl / 0.025).clamp(0.0, 1.0));
        let (dn_dn, dn_up) = (((-0.005 + 0.003 * l2_ex) * (1.0 - aw) - 0.009 * aw) * dt[k], ((bc.p.slew_dn_up + 0.008 * l2_ex) * (1.0 - 0.6 * aw)) * dt[k]);
        if act[k] > 0.5 { pfn[k] = (pfn[k] + (fn_tgt - pfn[k]).clamp(dn_dn, dn_up)).clamp(0.010, 0.30); }
        fn_raw[k] = pfn[k];
        ft_cap[k] = (mu[k] * tfn[k].max(0.05) * bc.p.ft_cone_scale).clamp(0.055, 0.22) * (0.5 + 0.5 * lam_a);
        let kd_b = bc.kd * (1.0 + bc.p.l2_kd_brake * l2_ex);
        (up_x[k], up_y[k]) = (-kd_b * vx[k] - bc.ms * mtx[k], -kd_b * vy[k] - bc.ms * mty[k]);
        let ff_sc = mu[k] * mfn[k] * bc.p.ff_base_gain * (1.0 - bc.p.ff_l2_atten * l2_ex) * tv_th[k] / tv_mag[k].max(1e-9);
        let chi_calm = ((0.36 - chi[k]) / 0.14).clamp(0.0, 1.0);
        let (idec, idt) = zoh_decay(0.78 + 0.216 * chi_calm, dt[k]);
        let ki = bc.p.ki_base * (if bc.en_m3 > 0.5 { 1.10 } else { 0.35 }) * chi_calm / (1.0 + 12.0 * vt_mag);
        let r_int = ((0.45 * mu[k] * mfn[k].max(0.012) + 0.012) * (0.15 + 0.85 * chi_calm)).min(0.08);
        if act[k] > 0.5 {
            let (nx, ny) = (idec * eix[k] + ki * epx[k] * idt, idec * eiy[k] + ki * epy[k] * idt);
            let sc_i = r_int / (nx * nx + ny * ny).sqrt().max(r_int).max(1e-12);
            (eix[k], eiy[k]) = (nx * sc_i, ny * sc_i);
        }
        (ua_x[k], ua_y[k]) = (bc.kp * epx[k] + lam_a * (bc.kd + ff_sc) * tvx[k] + (1.0 - 0.85 * l2_ex) * eix[k],
            bc.kp * epy[k] + lam_a * (bc.kd + ff_sc) * tvy[k] + (1.0 - 0.85 * l2_ex) * eiy[k]);
    }
    let (out_fn, out_tx, out_ty, out_sgn, pv_sum) = passivity_cert4(bc, act, dt, vx, vy, vn, fn_raw, ft_cap, up_x, up_y, ua_x, ua_y, sgn_x, &mut tk);
    let st_vec = sel4(act, [stiff_out[0] * bc.st_ref, stiff_out[1] * bc.st_ref, stiff_out[2] * bc.st_ref, stiff_out[3] * bc.st_ref], load4(&s.stiff_hat, base, take, bc.st_ref));
    store4_masked(&mut s.stiff_hat, base, take, st_vec); store4_masked(&mut s.mu_hat, base, take, mu);
    store4_masked(&mut s.tank_nd, base, take, tk); store4_masked(&mut s.vel_fx, base, take, vx); store4_masked(&mut s.vel_fy, base, take, vy);
    store4_masked(&mut s.prev_vn, base, take, sel4(act, vn, pvn)); store4_masked(&mut s.prev_vx, base, take, sel4(act, vx, pvx)); store4_masked(&mut s.prev_vy, base, take, sel4(act, vy, pvy));
    store4_masked(&mut s.prev_fn, base, take, pfn); store4_masked(&mut s.chi_ema, base, take, chi);
    store4_masked(&mut s.err_int_x, base, take, eix); store4_masked(&mut s.err_int_y, base, take, eiy);
    store4_masked(&mut s.m2_theta, base, take, m2_th); store4_masked(&mut s.m2_pvar, base, take, m2_pv);
    store4_masked(&mut s.cmd_fn, base, take, out_fn); store4_masked(&mut s.cmd_ftx, base, take, out_tx); store4_masked(&mut s.cmd_fty, base, take, out_ty);
    store4_masked(&mut s.signed_fn, base, take, out_sgn); store4_masked(&mut s.active_w, base, take, act);
    (cnt, any_lo, pv_sum)
}
