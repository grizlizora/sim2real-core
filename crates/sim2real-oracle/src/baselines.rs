//! Local analytical baseline surrogates (DR, RMA-10Hz, ASAP-delta) with tactile & force parity.

use sim2real_core::{ControlStepInput, ControlStepOutput, ScaleConfig, WrenchSplit};

pub trait BlackBoxController {
    fn name(&self) -> &'static str;
    fn reset(&mut self, scale: ScaleConfig, dt: f64);
    fn step(&mut self, inp: &ControlStepInput) -> ControlStepOutput;
}

fn pack_baseline(cmd_n: f64, cmd_t: [f64; 2], chi: f64) -> ControlStepOutput {
    ControlStepOutput {
        cmd_force_n: cmd_n, cmd_force_t: cmd_t, wrench: WrenchSplit::default(),
        chi_precursor: chi, yield_index: 0.0, abf_index: 0.0, ep2_kappa: 0.0,
        probing_active: 0, lex_level: 4, passivity_violation: 0.0,
    }
}

/// Baseline 1: Domain Randomization Robust PD + simple raw tactile edge guard (Peng 2018).
#[derive(Debug, Clone)]
pub struct DrRobustPd { scale: ScaleConfig, vel_filt: [f64; 2] }

impl DrRobustPd { pub fn new() -> Self { Self { scale: ScaleConfig::nominal(), vel_filt: [0.0; 2] } } }
impl Default for DrRobustPd { fn default() -> Self { Self::new() } }

impl BlackBoxController for DrRobustPd {
    fn name(&self) -> &'static str { "DR_Robust_PD" }
    fn reset(&mut self, scale: ScaleConfig, _dt: f64) { self.scale = scale; self.vel_filt = [0.0; 2]; }

    fn step(&mut self, inp: &ControlStepInput) -> ControlStepOutput {
        let sc = self.scale;
        let (kp, kd) = (0.055 * sc.stiff_ref(), 0.25 * sc.damp_ref());
        let mut cmd_t = [0.0; 2];
        for (i, slot) in cmd_t.iter_mut().enumerate() {
            self.vel_filt[i] = 0.20 * self.vel_filt[i] + 0.80 * inp.vel_t[i];
            let ff = 0.55 * inp.target_force_n * (inp.target_vel_t[i] / (0.0012 * sc.vel_ref())).tanh();
            let f = kp * (inp.target_pos_t[i] - inp.pos_t[i]) + kd * (inp.target_vel_t[i] - self.vel_filt[i]) + ff;
            *slot = f.clamp(-0.38 * sc.force_ref(), 0.38 * sc.force_ref());
        }
        // Uses raw tactile edge ratio (no calibration cancellation or fragility CBF).
        let edge_boost = if inp.tactile.edge_ratio > 0.55 { 1.20 } else { 1.0 };
        let cmd_n = (1.28 * edge_boost * inp.target_force_n).clamp(0.02 * sc.force_ref(), 0.45 * sc.force_ref());
        pack_baseline(cmd_n, cmd_t, 0.5 * inp.tactile.edge_ratio)
    }
}

/// Baseline 2: Velocity-gated Rapid Motor Adaptation (RMA 10 Hz, Kumar 2021) using tactile+force.
#[derive(Debug, Clone)]
pub struct Rma10Hz {
    scale: ScaleConfig, step_count: usize, mu_hat: f64, sum_ft: f64, sum_fn: f64, cnt: usize,
}

impl Rma10Hz { pub fn new() -> Self { Self { scale: ScaleConfig::nominal(), step_count: 0, mu_hat: 0.58, sum_ft: 0.0, sum_fn: 0.0, cnt: 0 } } }
impl Default for Rma10Hz { fn default() -> Self { Self::new() } }

impl BlackBoxController for Rma10Hz {
    fn name(&self) -> &'static str { "RMA_10Hz" }
    fn reset(&mut self, scale: ScaleConfig, _dt: f64) {
        self.scale = scale; self.step_count = 0; self.mu_hat = 0.58;
        self.sum_ft = 0.0; self.sum_fn = 0.0; self.cnt = 0;
    }

    fn step(&mut self, inp: &ControlStepInput) -> ControlStepOutput {
        let sc = self.scale;
        // Velocity-gated extrinsics accumulation (honest: ignores v == 0 samples!).
        if inp.vel_t[0].hypot(inp.vel_t[1]) > 0.0015 * sc.vel_ref() {
            self.sum_ft += inp.meas_force_t[0].hypot(inp.meas_force_t[1]);
            self.sum_fn += inp.meas_force_n.max(1e-9 * sc.force_ref());
            self.cnt += 1;
        }
        if self.step_count > 0 && self.step_count.is_multiple_of(100) && self.cnt > 5 {
            let mu_obs = (self.sum_ft / self.sum_fn).clamp(0.10, 1.2);
            self.mu_hat = 0.55 * self.mu_hat + 0.45 * mu_obs;
            self.sum_ft = 0.0; self.sum_fn = 0.0; self.cnt = 0;
        }
        self.step_count += 1;
        let (kp, kd) = (0.060 * sc.stiff_ref(), 0.24 * sc.damp_ref());
        let cap = 0.40 * sc.force_ref();
        let mut cmd_t = [0.0; 2];
        for (i, slot) in cmd_t.iter_mut().enumerate() {
            let ff = self.mu_hat * inp.meas_force_n * 0.85 * (inp.target_vel_t[i] / (0.0012 * sc.vel_ref())).tanh();
            let f = kp * (inp.target_pos_t[i] - inp.pos_t[i]) + kd * (inp.target_vel_t[i] - inp.vel_t[i]) + ff;
            *slot = f.clamp(-cap, cap);
        }
        let tac_margin = 1.0 + 0.35 * inp.tactile.edge_ratio;
        let grip = (1.12 * tac_margin * (0.55 / self.mu_hat.max(0.15)).clamp(0.85, 2.0)) * inp.target_force_n;
        pack_baseline(grip.clamp(0.02 * sc.force_ref(), 0.45 * sc.force_ref()), cmd_t, 0.5 * inp.tactile.edge_ratio)
    }
}

/// Baseline 3: ASAP Markovian Delta-Action Residual (He 2025) with BOTH tangential & normal delta_n!
#[derive(Debug, Clone)]
pub struct AsapMarkovDelta { scale: ScaleConfig, w_t: [[f64; 3]; 2], w_n: [f64; 3] }

impl AsapMarkovDelta { pub fn new() -> Self { Self { scale: ScaleConfig::nominal(), w_t: [[0.0; 3]; 2], w_n: [0.0; 3] } } }
impl Default for AsapMarkovDelta { fn default() -> Self { Self::new() } }

impl BlackBoxController for AsapMarkovDelta {
    fn name(&self) -> &'static str { "ASAP_Markov_Delta" }
    fn reset(&mut self, scale: ScaleConfig, _dt: f64) { self.scale = scale; self.w_t = [[0.0; 3]; 2]; self.w_n = [0.0; 3]; }

    fn step(&mut self, inp: &ControlStepInput) -> ControlStepOutput {
        let sc = self.scale;
        let (kp, kd) = (0.062 * sc.stiff_ref(), 0.24 * sc.damp_ref());
        let mut cmd_t = [0.0; 2];
        for (i, slot) in cmd_t.iter_mut().enumerate() {
            let ep = (inp.target_pos_t[i] - inp.pos_t[i]) / sc.l_ref;
            let ev = (inp.target_vel_t[i] - inp.vel_t[i]) / sc.vel_ref();
            let phi = [ep, ev, inp.vel_t[i] / sc.vel_ref()];
            let n2 = 1.0 + phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2];
            let d = (self.w_t[i][0] * phi[0] + self.w_t[i][1] * phi[1] + self.w_t[i][2] * phi[2])
                .clamp(-0.18, 0.18) * sc.force_ref();
            let ff = 0.58 * inp.target_force_n * (inp.target_vel_t[i] / (0.0012 * sc.vel_ref())).tanh();
            *slot = (kp * (inp.target_pos_t[i] - inp.pos_t[i]) + kd * (inp.target_vel_t[i] - inp.vel_t[i]) + ff + d)
                .clamp(-0.42 * sc.force_ref(), 0.42 * sc.force_ref());
            for (j, &p) in phi.iter().enumerate() {
                self.w_t[i][j] = (0.996 * self.w_t[i][j] + 0.06 * (ep + 0.4 * ev) * p / n2).clamp(-2.0, 2.0);
            }
        }
        // Adaptive Markov normal residual delta_n using normal force error & tactile edge!
        let en = (inp.target_force_n - inp.meas_force_n) / sc.force_ref();
        let phi_n = [en, inp.tactile.edge_ratio, inp.vel_n / sc.vel_ref()];
        let nn2 = 1.0 + phi_n[0] * phi_n[0] + phi_n[1] * phi_n[1] + phi_n[2] * phi_n[2];
        let delta_n = (self.w_n[0] * phi_n[0] + self.w_n[1] * phi_n[1] + self.w_n[2] * phi_n[2]).clamp(-0.08, 0.08) * sc.force_ref();
        for (j, &p) in phi_n.iter().enumerate() {
            self.w_n[j] = (0.996 * self.w_n[j] + 0.05 * en * p / nn2).clamp(-1.5, 1.5);
        }
        let cmd_n = (1.18 * inp.target_force_n + delta_n).clamp(0.02 * sc.force_ref(), 0.45 * sc.force_ref());
        pack_baseline(cmd_n, cmd_t, 0.5 * inp.tactile.edge_ratio)
    }
}
