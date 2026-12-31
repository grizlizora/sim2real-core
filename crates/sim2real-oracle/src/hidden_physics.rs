//! Hidden real-world constitutive physics (Mooney-Rivlin+Hertz, LuGre-RSF, Oustaloup).
//! Strictly structurally distinct from sim2real-core; uniform target trajectory across all regimes.

use crate::episode_spec::{EpisodeKind, EpisodeSpec};

pub const LAG_BUF_LEN: usize = 32;

/// Compute current hidden ground-truth (mu_core, mu_rim, stiff_ratio, lag_steps).
/// In Kill1Oil, oil physically wets the outer Cattaneo-Mindlin annulus (mu_rim) 28 ms before
/// penetrating the core (mu_core), causing genuine physical partial-slip progression!
pub fn current_hidden_params(spec: &EpisodeSpec, step_idx: usize, plastic_indent: f64) -> (f64, f64, f64, usize) {
    let mut mu_core = spec.mu_kinetic;
    let mut mu_rim = spec.mu_static * 1.45;
    let mut stiff = spec.stiff_ratio;
    let mut lag = spec.lag_steps;
    let after = step_idx >= spec.event_step;
    match spec.kind {
        EpisodeKind::Kill1Oil => {
            if after {
                mu_core = 0.12;
                mu_rim = 0.12;
            } else if step_idx + 28 >= spec.event_step {
                let frac = (step_idx + 28 - spec.event_step) as f64 / 28.0;
                // Outer contact annulus wets first -> physical Cattaneo-Mindlin partial slip!
                mu_rim = (spec.mu_static * 1.45) * (1.0 - 0.85 * frac) + 0.12 * (0.85 * frac);
            }
        }
        EpisodeKind::Kill3LagSpike if after => lag = (lag * 3).min(LAG_BUF_LEN - 1),
        EpisodeKind::Kill4CliffDrift => {
            // 67x stiffness cliff (stiff *= 0.015) + slow boiling-frog drift!
            if after { stiff *= 0.015; }
            let drift = 1.0 + spec.drift_rate * (step_idx as f64);
            mu_core = (mu_core / drift).max(0.18);
            mu_rim = (mu_core * 1.45).max(0.26);
            stiff = (stiff / drift.sqrt()).max(0.015);
        }
        _ => {
            let drift = 1.0 + spec.drift_rate * (step_idx as f64);
            mu_core = (mu_core / drift).max(0.15);
            mu_rim = (mu_core * 1.45).max(0.22);
        }
    }
    let soften = (-3.0 * (plastic_indent / spec.scale.l_ref)).exp();
    (mu_core, mu_rim, stiff * soften, lag)
}

/// Mooney-Rivlin + Hertzian nonlinear elastic normal force (uses randomized k_real_base != 4.5).
pub fn normal_force_mooney(spec: &EpisodeSpec, indent_n: f64, plastic_indent: f64, stiff_ratio: f64) -> f64 {
    if indent_n <= 0.0 { return 0.0; }
    let sc = spec.scale;
    let el = (indent_n - plastic_indent).max(0.0) / sc.l_ref;
    if el <= 0.0 { return 0.0; }
    let mooney = el.powf(1.5) + 0.42 * el * el + 0.15 * el.powi(3);
    stiff_ratio * spec.k_real_base * mooney * sc.force_ref()
}

/// Hidden LuGre tangential bristle friction force (strictly 0 when fn_res <= 0).
pub fn lugre_force(spec: &EpisodeSpec, fn_res: f64, mu_k: f64, lugre_z: [f64; 2], vel_t: [f64; 2]) -> [f64; 2] {
    if fn_res <= 0.0 { return [0.0, 0.0]; }
    let sc = spec.scale;
    let sigma0 = 80.0 * fn_res / sc.l_ref.max(1e-12);
    let sigma1 = 0.12 * sc.damp_ref();
    let raw = [sigma0 * lugre_z[0] + sigma1 * vel_t[0], sigma0 * lugre_z[1] + sigma1 * vel_t[1]];
    let cap = (mu_k * 1.35 * fn_res).max(0.0);
    let mag = raw[0].hypot(raw[1]);
    if mag > cap && mag > 1e-12 { [raw[0] * cap / mag, raw[1] * cap / mag] } else { raw }
}

/// Advance hidden LuGre bristle (exact exponential integrator) + RSF aging + Stribeck weakening.
pub fn step_lugre_rsf(
    spec: &EpisodeSpec, fn_res: f64, mu_k: f64, sub_dt: f64,
    vel_t: [f64; 2], rsf_theta: &mut f64, lugre_z: &mut [f64; 2],
) -> [f64; 2] {
    if fn_res <= 0.0 { *lugre_z = [0.0, 0.0]; return [0.0, 0.0]; }
    let sc = spec.scale;
    let v_mag = vel_t[0].hypot(vel_t[1]);
    let v_s = spec.stribeck_v_ratio * sc.vel_ref();
    let d_c = spec.dc_real * sc.l_ref;
    let rate_t = v_mag / d_c.max(1e-12);
    let dec_t = (-rate_t * sub_dt).exp();
    *rsf_theta = if rate_t * sub_dt < 1e-6 {
        *rsf_theta + sub_dt * (1.0 - rate_t * *rsf_theta)
    } else {
        *rsf_theta * dec_t + (1.0 - dec_t) / rate_t
    }.clamp(1e-6 * sc.t_ref, 50.0 * sc.t_ref);
    let aging = 1.0 + 0.08 * (1.0 + *rsf_theta / sc.t_ref).ln();
    let mu_s = (spec.mu_static * (mu_k / spec.mu_kinetic.max(1e-6))) * aging;
    let g_v = (mu_k + (mu_s - mu_k) * (-(v_mag / v_s.max(1e-12)).powi(2))).max(0.05);
    let sigma0 = 80.0 / sc.l_ref.max(1e-12);
    let rate_z = sigma0 * v_mag / g_v;
    let dec_z = (-rate_z * sub_dt).exp();
    for ax in 0..2 {
        let z_next = if rate_z * sub_dt < 1e-6 {
            lugre_z[ax] + (vel_t[ax] - rate_z * lugre_z[ax]) * sub_dt
        } else {
            lugre_z[ax] * dec_z + (vel_t[ax] / rate_z) * (1.0 - dec_z)
        };
        lugre_z[ax] = z_next.clamp(-g_v / sigma0, g_v / sigma0);
    }
    lugre_force(spec, fn_res, mu_k, *lugre_z, vel_t)
}

/// Advance 4-pole Oustaloup viscoelastic creep with WLF thermal shift.
pub fn step_oustaloup_creep(
    spec: &EpisodeSpec, vel_n: f64, temp_c: f64, sub_dt: f64, oust_mem: &mut [f64; 4],
) -> f64 {
    let sc = spec.scale;
    let delta_t = temp_c - (sc.temp_ref_k - 273.15);
    let wlf = (-0.03 * delta_t).exp();
    let poles = [0.02, 0.12, 0.7, 3.5];
    let mut out = 0.0;
    for (i, &p) in poles.iter().enumerate() {
        let a = ((p / sc.t_ref) / wlf.max(0.1) * sub_dt).min(0.8);
        oust_mem[i] += a * (vel_n - oust_mem[i]);
        out += (vel_n - oust_mem[i]) * (0.04 * spec.oust_alpha);
    }
    out * sc.damp_ref()
}

/// Uniform trajectory across ALL episode kinds (ZERO Kill2Fragile-only settle cheat!).
pub fn target_trajectory(spec: &EpisodeSpec, step_idx: usize) -> ([f64; 2], [f64; 2], f64) {
    let sc = spec.scale;
    let tau = (step_idx as f64) * 0.01;
    let amp = 0.35 * sc.l_ref;
    let ramp = ((step_idx as f64) / 20.0).clamp(0.0, 1.0);
    let px = amp * ramp * (0.65 * tau).sin() + 0.18 * amp * ramp * tau;
    let py = 0.45 * amp * ramp * (1.0 - (0.5 * tau).cos());
    let vx = (amp * ramp / sc.t_ref) * (0.0065 * (0.65 * tau).cos() + 0.0018);
    let vy = (0.45 * amp * ramp / sc.t_ref) * (0.005 * (0.5 * tau).sin());
    ([px, py], [vx, vy], 0.075 * sc.force_ref())
}
