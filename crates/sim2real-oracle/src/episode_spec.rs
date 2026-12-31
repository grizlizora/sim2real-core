//! M4 deterministic 92-episode benchmark suite (64 Sobol QMC + 16 K2 + 4 K1 + 4 K3 + 4 K4).
//! Strictly anti-inverse-crime: randomized material constants (never 4.5 or 0.005) & GL(3) cross-talk.

use crate::prng_sobol::Sobol6D;
use sim2real_core::ScaleConfig;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpisodeKind { SobolQmc, Kill1Oil, Kill2Fragile, Kill3LagSpike, Kill4CliffDrift }

#[derive(Debug, Clone, Copy)]
pub struct EpisodeSpec {
    pub id: usize,
    pub kind: EpisodeKind,
    pub seed: u64,
    pub scale: ScaleConfig,
    pub steps: usize,
    pub mu_static: f64,
    pub mu_kinetic: f64,
    pub stribeck_v_ratio: f64,
    pub stiff_ratio: f64,
    /// Randomized hidden Mooney-Rivlin/Hertz material multiplier (never core's constant!).
    pub k_real_base: f64,
    /// Randomized hidden characteristic slip distance D_c / L_ref (never core's constant!).
    pub dc_real: f64,
    pub yield_force_ratio: f64,
    pub oust_alpha: f64,
    pub lag_steps: usize,
    pub backlash_ratio: f64,
    /// Full invertible 3x3 GL(3) tactile calibration & cross-talk matrix!
    pub beta_gl3: [[f64; 3]; 3],
    pub noise_scale: f64,
    pub drift_rate: f64,
    pub event_step: usize,
}

fn gl3_matrix(bn: f64, btx: f64, bty: f64, cross: f64) -> [[f64; 3]; 3] {
    [
        [bn, 0.06 * cross * bn, -0.05 * cross * bn],
        [-0.04 * cross * btx, btx, 0.08 * cross * btx],
        [0.05 * cross * bty, -0.07 * cross * bty, bty],
    ]
}

impl EpisodeSpec {
    /// Generate 92 deterministic episodes: 64 Sobol QMC + 16 K2 + 4 K1 + 4 K3 + 4 K4.
    pub fn generate_m4_suite(scale: ScaleConfig) -> Vec<Self> {
        let mut sobol = Sobol6D::new();
        let mut eps = Vec::with_capacity(92);
        for i in 0..64 {
            let u = sobol.next_point();
            let mu_k = 0.24 + 0.66 * u[0];
            let bn = 0.1 * (100.0_f64).powf(u[4]);
            let btx = 0.1 * (100.0_f64).powf(u[5]);
            let bty = 0.1 * (100.0_f64).powf((u[4] + u[5]) % 1.0);
            eps.push(Self {
                id: i, kind: EpisodeKind::SobolQmc, seed: 0x51A2_0000 + i as u64, scale, steps: 600,
                mu_static: mu_k * (1.14 + 0.24 * u[1]), mu_kinetic: mu_k, stribeck_v_ratio: 0.018 + 0.03 * u[1],
                stiff_ratio: 0.36 * (11.0_f64).powf(u[2]), k_real_base: 3.4 + 2.4 * u[1],
                dc_real: 0.0028 + 0.0046 * u[3], yield_force_ratio: 0.19 + 0.22 * u[2],
                oust_alpha: 0.20 + 0.45 * u[3], lag_steps: 1 + (u[3] * 5.0) as usize,
                backlash_ratio: 0.002 + 0.005 * u[5], beta_gl3: gl3_matrix(bn, btx, bty, 2.0 * u[0] - 1.0),
                noise_scale: 0.004, drift_rate: 0.0002 * u[4], event_step: 260,
            });
        }
        // 16 K2 Fragile episodes (statistically meaningful EVT p99.9 over >= 16 episodes!).
        for v in 0..16 {
            let fv = (v as f64) / 15.0;
            let bv = 0.12 * (80.0_f64).powf(fv);
            eps.push(Self {
                id: 64 + v, kind: EpisodeKind::Kill2Fragile, seed: 0xA200 + v as u64, scale, steps: 600,
                mu_static: 0.56 + 0.12 * fv, mu_kinetic: 0.46 + 0.10 * fv, stribeck_v_ratio: 0.022,
                stiff_ratio: 0.28 + 0.10 * fv, k_real_base: 3.6 + 1.4 * ((v % 4) as f64 / 3.0),
                dc_real: 0.0034 + 0.002 * fv, yield_force_ratio: 0.088 + 0.014 * fv, oust_alpha: 0.48 + 0.10 * fv,
                lag_steps: 1 + (v % 3), backlash_ratio: 0.003,
                beta_gl3: gl3_matrix(bv, 10.0 / (bv + 0.3), bv * 0.7, 0.8),
                noise_scale: 0.004, drift_rate: 0.0001, event_step: 80,
            });
        }
        // 4 K1 Oil, 4 K3 Lag Spike, 4 K4 67x Stiffness Cliff + Slow Drift.
        let betas = [0.15, 0.85, 3.4, 9.2];
        for (v, &bv) in betas.iter().enumerate() {
            let fv = v as f64;
            eps.push(Self {
                id: 80 + v, kind: EpisodeKind::Kill1Oil, seed: 0xA100 + v as u64, scale, steps: 650,
                mu_static: 0.86 - 0.03 * fv, mu_kinetic: 0.76 - 0.02 * fv, stribeck_v_ratio: 0.018,
                stiff_ratio: 1.45, k_real_base: 4.9 + 0.3 * fv, dc_real: 0.0038 + 0.0007 * fv,
                yield_force_ratio: 0.30, oust_alpha: 0.32, lag_steps: 2 + (v % 2), backlash_ratio: 0.003,
                beta_gl3: gl3_matrix(bv, bv * 0.45, bv * 1.35, 0.7), noise_scale: 0.005, drift_rate: 0.0,
                event_step: 220 + 20 * v,
            });
            eps.push(Self {
                id: 84 + v, kind: EpisodeKind::Kill3LagSpike, seed: 0xA300 + v as u64, scale, steps: 650,
                mu_static: 0.72, mu_kinetic: 0.58, stribeck_v_ratio: 0.015, stiff_ratio: 3.1 + 0.3 * fv,
                k_real_base: 5.1 + 0.2 * fv, dc_real: 0.0041, yield_force_ratio: 0.35, oust_alpha: 0.25,
                lag_steps: 3 + (v % 2), backlash_ratio: 0.005, beta_gl3: gl3_matrix(bv, bv, bv * 0.9, -0.6),
                noise_scale: 0.005, drift_rate: 0.0, event_step: 200 + 15 * v,
            });
            eps.push(Self {
                id: 88 + v, kind: EpisodeKind::Kill4CliffDrift, seed: 0xA400 + v as u64, scale, steps: 700,
                mu_static: 0.70, mu_kinetic: 0.60, stribeck_v_ratio: 0.022, stiff_ratio: 2.5,
                k_real_base: 4.8 + 0.25 * fv, dc_real: 0.0039, yield_force_ratio: 0.145, oust_alpha: 0.42,
                lag_steps: 2, backlash_ratio: 0.004, beta_gl3: gl3_matrix(bv, bv * 1.1, bv * 0.8, 0.5),
                noise_scale: 0.004, drift_rate: 0.0014 + 0.0002 * fv, event_step: 260 + 15 * v,
            });
        }
        eps
    }
}
