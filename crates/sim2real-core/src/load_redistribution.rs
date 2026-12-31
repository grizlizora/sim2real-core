//! Heterogeneous Multi-Contact Tangential Load Redistribution & 12-Sector Cache.
use crate::{contracts::ControlStepInput, simd_batch::ContactBatchSoA};

const TAN30: f64 = 0.577_350_269_189_625_7;
const TAN60: f64 = 1.732_050_807_568_877_2;

/// Compact 100-byte Copy per-sector cache preserving heterogeneous `(mu_hat, ln_stiff_nd)`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SectorHeteroCache { pub mu_hat: [f32; 12], pub ln_stiff_nd: [f32; 12], pub mask: u16 }

#[derive(Debug, Clone, Copy, Default)]
pub struct RedistributionReport { pub offloaded_shear_norm: f64, pub max_cone_utilization: f64, pub saturated_count: usize }

/// Exact zero-atan2 12-sector (30-deg) azimuth classifier in `0..12`.
#[inline]
pub fn contact_sector(px: f64, py: f64, cx: f64, cy: f64) -> usize {
    let (dx, dy) = (px - cx, py - cy);
    let (ax, ay) = (dx.abs(), dy.abs());
    let sub = if ay < TAN30 * ax { 0usize } else if ay < TAN60 * ax { 1 } else { 2 };
    match (dx >= 0.0, dy >= 0.0) { (true, true) => sub, (false, true) => 5 - sub, (false, false) => 6 + sub, (true, false) => 11 - sub }
}

impl SectorHeteroCache {
    pub const fn new() -> Self { Self { mu_hat: [0.55; 12], ln_stiff_nd: [0.0; 12], mask: 0 } }

    pub fn seed_batch<const C: usize>(&self, b: &mut ContactBatchSoA<C>, inputs: &[ControlStepInput], n: usize, cx: f64, cy: f64) {
        if self.mask == 0 { return; }
        let (fin, st_ref) = (|x: f64| if x.is_finite() { x } else { 0.0 }, b.config.scale.stiff_ref().max(1e-30));
        for (i, inp) in inputs.iter().enumerate().take(n.min(C)) {
            let s = contact_sector(fin(inp.pos_t[0]), fin(inp.pos_t[1]), cx, cy);
            if (self.mask & (1u16 << s)) != 0 {
                let th = (self.ln_stiff_nd[s] as f64).clamp(-4.8, 3.9);
                (b.mu_hat[i], b.m2_theta[i], b.stiff_hat[i]) = ((self.mu_hat[s] as f64).clamp(0.08, 1.40), th, th.exp() * st_ref);
            }
        }
    }

    pub fn update_from_batch<const C: usize>(&mut self, b: &ContactBatchSoA<C>, inputs: &[ControlStepInput], n: usize, cx: f64, cy: f64) {
        let fin = |x: f64| if x.is_finite() { x } else { 0.0 };
        let (mut m_s, mut th_s, mut cnt) = ([0.0_f64; 12], [0.0_f64; 12], [0.0_f64; 12]);
        for (i, inp) in inputs.iter().enumerate().take(n.min(C)) {
            if b.active_w[i] <= 0.0 { continue; }
            let s = contact_sector(fin(inp.pos_t[0]), fin(inp.pos_t[1]), cx, cy);
            (m_s[s], th_s[s], cnt[s]) = (m_s[s] + b.mu_hat[i], th_s[s] + b.m2_theta[i], cnt[s] + 1.0);
        }
        for s in 0..12 {
            if cnt[s] > 0.0 { (self.mu_hat[s], self.ln_stiff_nd[s]) = ((m_s[s] / cnt[s]) as f32, (th_s[s] / cnt[s]) as f32); self.mask |= 1u16 << s; }
        }
    }
}

impl Default for SectorHeteroCache { fn default() -> Self { Self::new() } }

/// Zero-heap 12-sector 6D wrench aggregator (zero atan2, NaN-safe) for Caratheodory <= 7.
pub fn aggregate_sectors_12(
    inputs: &[ControlStepInput], cmd_fn: &[f64], cmd_ftx: &[f64], cmd_fty: &[f64], active_w: &[f64], d_scale: f64,
) -> ([[f64; 6]; 12], [f64; 12]) {
    let fin = |x: f64| if x.is_finite() { x } else { 0.0 };
    let n = inputs.len().min(cmd_fn.len()).min(cmd_ftx.len()).min(cmd_fty.len()).min(active_w.len());
    let (mut cx, mut cy, mut cnt) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n { if active_w[i] > 0.0 { (cx, cy, cnt) = (cx + fin(inputs[i].pos_t[0]), cy + fin(inputs[i].pos_t[1]), cnt + 1.0); } }
    if cnt > 0.0 { (cx, cy) = (cx / cnt, cy / cnt); }
    let (mut w12, mut wt12) = ([[0.0_f64; 6]; 12], [0.0_f64; 12]);
    for i in 0..n {
        if active_w[i] <= 0.0 { continue; }
        let (px, py, pz) = (fin(inputs[i].pos_t[0]), fin(inputs[i].pos_t[1]), fin(inputs[i].indent_n).max(0.0));
        let (sec, f) = (contact_sector(px, py, cx, cy), [fin(cmd_ftx[i]), fin(cmd_fty[i]), fin(cmd_fn[i] * d_scale)]);
        let wi = [f[0], f[1], f[2], py * f[2] - pz * f[1], pz * f[0] - px * f[2], px * f[1] - py * f[0]];
        for (dst, &v) in w12[sec].iter_mut().zip(&wi) { *dst += v; }
        wt12[sec] = 1.0;
    }
    (w12, wt12)
}

/// 3-pass Helmholtz-Hodge synergy, water-filling cone offloading, & exact tank passivity certification.
pub fn redistribute_tangential_loads<const C: usize>(
    b: &mut ContactBatchSoA<C>, inputs: &[ControlStepInput], n: usize, d_scale: f64,
) -> RedistributionReport {
    let (fin, lim, sc, en_m6) = (|x: f64| if x.is_finite() { x } else { 0.0 }, n.min(C).min(inputs.len()), b.config.scale, b.config.ablation.enable_m6_tank_guard);
    let (f_ref, v_ref, t_ref) = (sc.force_ref().max(1e-30), sc.vel_ref().max(1e-30), sc.t_ref.max(1e-30));
    let eps_f = 1e-12 * f_ref;
    let (mut cap, mut f0x, mut f0y, mut fx, mut fy) = ([0.0_f64; C], [0.0_f64; C], [0.0_f64; C], [0.0_f64; C], [0.0_f64; C]);
    let (mut sum_r, mut n_act, mut net_x, mut net_y) = (0.0_f64, 0usize, 0.0_f64, 0.0_f64);
    for i in 0..lim {
        if b.active_w[i] <= 0.0 { continue; }
        let lam_a = (1.0 - 0.38 * if b.chi_ema[i] > 0.36 { ((b.chi_ema[i] - 0.36) / 0.56).clamp(0.0, 1.0) } else { 0.0 }).clamp(0.62, 1.0);
        cap[i] = (0.95 * b.mu_hat[i] * (b.cmd_fn[i] * d_scale).max(0.0) * lam_a).min(0.22 * f_ref * lam_a);
        (f0x[i], f0y[i], fx[i], fy[i]) = (b.cmd_ftx[i], b.cmd_fty[i], b.cmd_ftx[i], b.cmd_fty[i]);
        (sum_r, n_act, net_x, net_y) = (sum_r + cap[i], n_act + 1, net_x + f0x[i], net_y + f0y[i]);
    }
    if n_act >= 2 && sum_r > eps_f {
        let inv_n = 1.0 / (n_act as f64);
        for i in 0..lim { if b.active_w[i] > 0.0 { let wd = cap[i] / sum_r - inv_n; (fx[i], fy[i]) = (f0x[i] + wd * net_x, f0y[i] + wd * net_y); } }
        let mut h = [0.0_f64; C];
        for _ in 0..3 {
            let (mut dx, mut dy, mut sum_h) = (0.0_f64, 0.0_f64, 0.0_f64);
            for i in 0..lim {
                if b.active_w[i] <= 0.0 { h[i] = 0.0; continue; }
                let m = (fx[i] * fx[i] + fy[i] * fy[i]).sqrt();
                if m > cap[i] && m > eps_f { let s = cap[i] / m; (dx, dy, fx[i], fy[i], h[i]) = (dx + fx[i] * (1.0 - s), dy + fy[i] * (1.0 - s), fx[i] * s, fy[i] * s, 0.0); }
                else { h[i] = (cap[i] - m).max(0.0); sum_h += h[i]; }
            }
            let dn = (dx * dx + dy * dy).sqrt();
            if dn <= eps_f || sum_h <= eps_f { break; }
            let frac = (sum_h / dn).min(1.0) / sum_h;
            for i in 0..lim { if h[i] > 0.0 { let a = frac * h[i]; (fx[i], fy[i]) = (fx[i] + a * dx, fy[i] + a * dy); } }
        }
    }
    let (mut off_sum, mut max_u, mut sat_cnt) = (0.0_f64, 0.0_f64, 0usize);
    for (i, inp) in inputs.iter().enumerate().take(lim) {
        if b.active_w[i] <= 0.0 { continue; }
        let m = (fx[i] * fx[i] + fy[i] * fy[i]).sqrt();
        if m > cap[i] && m > eps_f { let s = cap[i] / m; (fx[i], fy[i]) = (fx[i] * s, fy[i] * s); }
        let (dfx, dfy) = (fx[i] - f0x[i], fy[i] - f0y[i]);
        if en_m6 && (dfx * dfx + dfy * dfy) > 0.0 {
            let dt_nd = ((if inp.dt.is_finite() && inp.dt > 0.0 { inp.dt } else { t_ref }) / t_ref).clamp(0.1, 10.0);
            let de = (((dfx * b.vel_fx[i] + dfy * b.vel_fy[i]) / f_ref).max(0.0)).max(((dfx * fin(inp.vel_t[0]) + dfy * fin(inp.vel_t[1])) / (f_ref * v_ref)).max(0.0)) * dt_nd;
            let av = (b.tank_nd[i] - b.config.tank_min_ratio).max(0.0);
            if de > av && de > 1e-16 {
                let g = ((av / de).clamp(0.0, 1.0) * (1.0 - 1e-12)).max(0.0);
                (fx[i], fy[i]) = (f0x[i] + g * dfx, f0y[i] + g * dfy);
                b.tank_nd[i] = (b.tank_nd[i] - g * de).clamp(b.config.tank_min_ratio, b.config.tank_max_ratio);
            } else if de > 0.0 { b.tank_nd[i] = (b.tank_nd[i] - de).clamp(b.config.tank_min_ratio, b.config.tank_max_ratio); }
        }
        (b.cmd_ftx[i], b.cmd_fty[i]) = (fx[i], fy[i]);
        off_sum += ((fx[i] - f0x[i]).powi(2) + (fy[i] - f0y[i]).powi(2)).sqrt();
        if cap[i] > eps_f { let u = (fx[i] * fx[i] + fy[i] * fy[i]).sqrt() / cap[i]; max_u = max_u.max(u); if u >= 0.999 { sat_cnt += 1; } }
    }
    RedistributionReport { offloaded_shear_norm: 0.5 * off_sum, max_cone_utilization: max_u, saturated_count: sat_cnt }
}
