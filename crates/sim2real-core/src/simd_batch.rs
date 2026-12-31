//! Zero-unsafe, zero-heap, 64B cache-line aligned `ContactBatchSoA<MAX_CONTACTS>` (`C = 128`).
use crate::{
    config::CoreConfig, contracts::{ContactState, ControlStepInput},
    load_redistribution::redistribute_tangential_loads, simd_kernel::step_chunk4, simd_math::BatchConst, step::CoreController,
};

pub const MAX_CONTACTS: usize = 128;

/// Exact O(N) shifted two-pass variance Weighted Hodge H^1 internal squeeze energy.
#[inline]
pub fn hodge_h1_squeeze_linear(forces_n: &[f64], stiffs: &[f64], weights: &[f64]) -> f64 {
    let (n, mut sum_f, mut sum_k, mut cnt) = (forces_n.len().min(stiffs.len()).min(weights.len()), 0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n { if weights[i] > 0.0 && forces_n[i].is_finite() && stiffs[i].is_finite() { (sum_f, sum_k, cnt) = (sum_f + forces_n[i], sum_k + stiffs[i].max(1e-30), cnt + 1.0); } }
    if cnt < 2.0 { return 0.0; }
    let (mean_f, mut sum_dev2) = (sum_f / cnt, 0.0_f64);
    for i in 0..n { if weights[i] > 0.0 && forces_n[i].is_finite() && stiffs[i].is_finite() { let d = forces_n[i] - mean_f; sum_dev2 += d * d; } }
    0.5 * (sum_dev2 / cnt) / (sum_k / cnt).max(1e-30)
}

#[derive(Debug, Clone, Copy)]
pub struct BatchStepSummary {
    pub active_count: usize, pub net_cmd_n: f64, pub net_cmd_t: [f64; 2],
    pub hodge_squeeze_energy: f64, pub decompressed: bool, pub passivity_violation: f64,
    pub decomp_scale: f64, pub offloaded_shear_norm: f64, pub max_cone_utilization: f64,
    pub bary_mu: f64, pub bary_stiff: f64, pub bary_tank_nd: f64, pub bary_chi: f64,
    pub bary_oust_n: [f64; 2], pub bary_oust_t: [f64; 4],
    pub bary_prev_fn: f64, pub bary_vel_f: [f64; 2], pub bary_err_int: [f64; 2],
}

#[repr(C, align(64))]
#[derive(Debug, Clone)]
pub struct ContactBatchSoA<const C: usize> {
    pub stiff_hat: [f64; C], pub mu_hat: [f64; C], pub tank_nd: [f64; C],
    pub vel_fx: [f64; C], pub vel_fy: [f64; C], pub prev_vn: [f64; C], pub prev_vx: [f64; C], pub prev_vy: [f64; C],
    pub oust_n: [[f64; C]; 2], pub oust_t: [[f64; C]; 4], pub prev_fn: [f64; C], pub chi_ema: [f64; C],
    pub err_int_x: [f64; C], pub err_int_y: [f64; C], pub m2_theta: [f64; C], pub m2_pvar: [f64; C], pub cusum_s: [f64; C],
    pub cmd_fn: [f64; C], pub cmd_ftx: [f64; C], pub cmd_fty: [f64; C], pub signed_fn: [f64; C], pub active_w: [f64; C],
    pub config: CoreConfig,
}

impl<const C: usize> ContactBatchSoA<C> {
    pub fn new(config: CoreConfig) -> Self {
        Self {
            stiff_hat: [config.scale.stiff_ref(); C], mu_hat: [config.mu_prior; C], tank_nd: [config.tank_init_ratio; C],
            vel_fx: [0.0; C], vel_fy: [0.0; C], prev_vn: [0.0; C], prev_vx: [0.0; C], prev_vy: [0.0; C],
            oust_n: [[0.0; C]; 2], oust_t: [[0.0; C]; 4], prev_fn: [0.024; C], chi_ema: [0.0; C],
            err_int_x: [0.0; C], err_int_y: [0.0; C], m2_theta: [0.0; C], m2_pvar: [1.0; C], cusum_s: [0.0; C],
            cmd_fn: [0.0; C], cmd_ftx: [0.0; C], cmd_fty: [0.0; C], signed_fn: [0.0; C], active_w: [0.0; C], config,
        }
    }

    pub fn from_controller(ctrl: &CoreController) -> Self {
        let sc = ctrl.config.scale;
        let tk_nd = (ctrl.state.tank_energy / sc.energy_ref().max(1e-30)).clamp(0.0, ctrl.config.tank_max_ratio);
        let th = (ctrl.state.stiff_hat / sc.stiff_ref().max(1e-30)).clamp(0.01, 48.0).ln();
        Self {
            stiff_hat: [ctrl.state.stiff_hat; C], mu_hat: [ctrl.state.mu_hat; C], tank_nd: [tk_nd; C],
            vel_fx: [ctrl.vel_filt_nd[0]; C], vel_fy: [ctrl.vel_filt_nd[1]; C], prev_vn: [0.0; C], prev_vx: [0.0; C], prev_vy: [0.0; C],
            oust_n: [[ctrl.state.oust_n[0]; C], [ctrl.state.oust_n[1]; C]],
            oust_t: [[ctrl.state.oust_t[0]; C], [ctrl.state.oust_t[1]; C], [ctrl.state.oust_t[2]; C], [ctrl.state.oust_t[3]; C]],
            prev_fn: [ctrl.prev_fn_cmd_nd; C], chi_ema: [ctrl.state.chi_precursor; C], err_int_x: [ctrl.err_int_nd[0]; C], err_int_y: [ctrl.err_int_nd[1]; C],
            m2_theta: [th; C], m2_pvar: [1.0; C], cusum_s: [0.0; C],
            cmd_fn: [0.0; C], cmd_ftx: [0.0; C], cmd_fty: [0.0; C], signed_fn: [0.0; C], active_w: [0.0; C], config: ctrl.config,
        }
    }

    pub fn seed_from_controller(&mut self, ctrl: &CoreController, _n: usize) { *self = Self::from_controller(ctrl); }

    pub fn step_batch(&mut self, inputs: &[ControlStepInput], count: usize) -> BatchStepSummary {
        let (n, sc) = (count.min(inputs.len()).min(C), self.config.scale);
        if n == 0 {
            return BatchStepSummary {
                active_count: 0, net_cmd_n: 0.0, net_cmd_t: [0.0, 0.0], hodge_squeeze_energy: 0.0, decompressed: false,
                passivity_violation: 0.0, decomp_scale: 1.0, offloaded_shear_norm: 0.0, max_cone_utilization: 0.0,
                bary_mu: self.config.mu_prior, bary_stiff: sc.stiff_ref(), bary_tank_nd: self.config.tank_init_ratio,
                bary_chi: 0.0, bary_oust_n: [0.0; 2], bary_oust_t: [0.0; 4], bary_prev_fn: 0.024, bary_vel_f: [0.0; 2], bary_err_int: [0.0; 2],
            };
        }
        let bc = BatchConst::from_config(self.config, inputs[0].temperature_c);
        let cx = inputs[..n].iter().map(|x| if x.pos_t[0].is_finite() { x.pos_t[0] } else { 0.0 }).sum::<f64>() / (n as f64);
        let (mut active_count, mut any_lo, mut pv_sum, mut idx) = (0usize, false, 0.0_f64, 0usize);
        while idx < n {
            let take = (n - idx).min(4);
            let (c4, lo4, pv4) = step_chunk4(self, idx, &inputs[idx..idx + take], &bc, cx);
            (active_count, any_lo, pv_sum, idx) = (active_count + c4, any_lo || lo4, pv_sum + pv4, idx + take);
        }
        let hodge_e = hodge_h1_squeeze_linear(&self.signed_fn[..n], &self.stiff_hat[..n], &self.active_w[..n]);
        let decompressed = any_lo && (hodge_e / bc.e_ref) > 1e-6;
        let (d_scale, w_floor) = (if decompressed { 0.65 } else { 1.0 }, bc.f_ref * 1e-9);
        let red = redistribute_tangential_loads(self, &inputs[..n], n, d_scale);
        let (mut net_n, mut net_x, mut net_y, mut w_sum) = (0.0, 0.0, 0.0, 0.0);
        let (mut mu_s, mut k_s, mut tk_s, mut chi_s, mut pfn_s) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut on_s, mut ot_s, mut vf_s, mut ei_s) = ([0.0; 2], [0.0; 4], [0.0; 2], [0.0; 2]);
        for i in 0..n {
            if self.active_w[i] <= 0.0 { continue; }
            let fn_i = self.cmd_fn[i] * d_scale;
            let w = fn_i.max(w_floor);
            (net_n, net_x, net_y, w_sum) = (net_n + fn_i, net_x + self.cmd_ftx[i], net_y + self.cmd_fty[i], w_sum + w);
            (mu_s, k_s, tk_s, chi_s, pfn_s) = (mu_s + w * self.mu_hat[i], k_s + w * self.stiff_hat[i], tk_s + w * self.tank_nd[i], chi_s + w * self.chi_ema[i], pfn_s + w * self.prev_fn[i]);
            (vf_s[0], vf_s[1], ei_s[0], ei_s[1]) = (vf_s[0] + w * self.vel_fx[i], vf_s[1] + w * self.vel_fy[i], ei_s[0] + w * self.err_int_x[i], ei_s[1] + w * self.err_int_y[i]);
            for (p, slot) in on_s.iter_mut().enumerate() { *slot += w * self.oust_n[p][i]; }
            for (p, slot) in ot_s.iter_mut().enumerate() { *slot += w * self.oust_t[p][i]; }
        }
        let inv = if w_sum > 0.0 { 1.0 / w_sum } else { 0.0 };
        BatchStepSummary {
            active_count, net_cmd_n: net_n, net_cmd_t: [net_x, net_y], hodge_squeeze_energy: hodge_e,
            decompressed, passivity_violation: pv_sum, decomp_scale: d_scale,
            offloaded_shear_norm: red.offloaded_shear_norm, max_cone_utilization: red.max_cone_utilization,
            bary_mu: if w_sum > 0.0 { mu_s * inv } else { self.config.mu_prior }, bary_stiff: if w_sum > 0.0 { k_s * inv } else { sc.stiff_ref() },
            bary_tank_nd: if w_sum > 0.0 { tk_s * inv } else { self.config.tank_init_ratio }, bary_chi: chi_s * inv,
            bary_oust_n: [on_s[0] * inv, on_s[1] * inv], bary_oust_t: [ot_s[0] * inv, ot_s[1] * inv, ot_s[2] * inv, ot_s[3] * inv],
            bary_prev_fn: if w_sum > 0.0 { pfn_s * inv } else { 0.024 }, bary_vel_f: [vf_s[0] * inv, vf_s[1] * inv], bary_err_int: [ei_s[0] * inv, ei_s[1] * inv],
        }
    }

    pub fn merge_into_state(&self, state: &mut ContactState, sum: &BatchStepSummary) {
        if sum.active_count == 0 { return; }
        let e_ref = self.config.scale.energy_ref();
        (state.mu_hat, state.stiff_hat, state.chi_precursor) = (sum.bary_mu, sum.bary_stiff, sum.bary_chi);
        state.tank_energy = (sum.bary_tank_nd * e_ref).clamp(self.config.tank_min_ratio * e_ref, self.config.tank_max_ratio * e_ref);
        (state.oust_n[0], state.oust_n[1]) = (sum.bary_oust_n[0], sum.bary_oust_n[1]);
        state.oust_t[..4].copy_from_slice(&sum.bary_oust_t);
    }

    pub fn bary_aux(&self, ctrl: &mut CoreController, sum: &BatchStepSummary) {
        if sum.active_count == 0 { return; }
        self.merge_into_state(&mut ctrl.state, sum);
        (ctrl.prev_fn_cmd_nd, ctrl.vel_filt_nd, ctrl.err_int_nd) = (sum.bary_prev_fn, sum.bary_vel_f, sum.bary_err_int);
    }
}
