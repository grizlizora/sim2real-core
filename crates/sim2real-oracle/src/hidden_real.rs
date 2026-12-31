//! 7-axis asymmetric hidden real-world oracle S_real (M4 anti-inverse-crime).
//! Coupled i128 momentum reflux (vel_t derived from p_body_i128), real Cattaneo-Mindlin
//! partial-slip physics (ZERO synthetic K1 countdown!), GL(3) cross-talk + Student-t.

use crate::episode_spec::{EpisodeKind, EpisodeSpec};
use crate::hidden_physics::{
    current_hidden_params, lugre_force, normal_force_mooney, step_lugre_rsf,
    step_oustaloup_creep, target_trajectory, LAG_BUF_LEN,
};
use crate::prng_sobol::CounterPrng;
use sim2real_core::{ControlStepInput, TactileSample};

const REFLUX_SCALE: f64 = 1.0e15;

#[derive(Debug, Clone)]
pub struct HiddenStepDiag {
    pub tracking_err_norm: f64, pub slip_vel_norm: f64, pub stress_ratio: f64,
    pub fn_track_ratio: f64, pub dir_align_prod: f64,
    pub oil_precursor_active: bool, pub macro_slip_now: bool,
}

#[derive(Debug, Clone)]
pub struct HiddenRealPlant {
    spec: EpisodeSpec, prng: CounterPrng, step_idx: usize,
    pos_t: [f64; 2], vel_t: [f64; 2], indent_n: f64, vel_n: f64, plastic_indent: f64,
    lugre_z: [f64; 2], rsf_theta: f64, oust_mem: [f64; 4], wear_cum: f64, temp_c: f64,
    lag_n: [f64; LAG_BUF_LEN], lag_t: [[f64; 2]; LAG_BUF_LEN], lag_head: usize,
    p_body_i128: [i128; 2], p_env_i128: [i128; 2], p_ext_i128: [i128; 2],
}

impl HiddenRealPlant {
    pub fn new(spec: EpisodeSpec) -> Self {
        let nom_fn = 0.025 * spec.scale.force_ref();
        Self {
            spec, prng: CounterPrng::new(spec.seed), step_idx: 0, pos_t: [0.0; 2], vel_t: [0.0; 2],
            indent_n: 0.007 * spec.scale.l_ref, vel_n: 0.0, plastic_indent: 0.0, lugre_z: [0.0; 2],
            rsf_theta: 7.5 * spec.scale.t_ref, oust_mem: [0.0; 4], wear_cum: 0.0,
            temp_c: spec.scale.temp_ref_k - 273.15,
            lag_n: [nom_fn; LAG_BUF_LEN], lag_t: [[0.0; 2]; LAG_BUF_LEN], lag_head: 0,
            p_body_i128: [0; 2], p_env_i128: [0; 2], p_ext_i128: [0; 2],
        }
    }

    pub fn reflux_error_ulp(&self) -> i128 {
        (self.p_body_i128[0] + self.p_env_i128[0] - self.p_ext_i128[0]).abs()
            + (self.p_body_i128[1] + self.p_env_i128[1] - self.p_ext_i128[1]).abs()
    }

    pub fn observe(&mut self) -> ControlStepInput {
        let sc = self.spec.scale;
        let (t_pos, t_vel, t_fn) = target_trajectory(&self.spec, self.step_idx);
        let (mu_core, mu_rim, stiff_eff, _) = current_hidden_params(&self.spec, self.step_idx, self.plastic_indent);
        let fn_true = normal_force_mooney(&self.spec, self.indent_n, self.plastic_indent, stiff_eff);
        let ft_true = lugre_force(&self.spec, fn_true, mu_core, self.lugre_z, self.vel_t);
        let q_rim = if fn_true > 1e-9 * sc.force_ref() {
            (ft_true[0].hypot(ft_true[1]) / (mu_rim * fn_true)).clamp(0.0, 0.995)
        } else { 0.0 };
        let edge_ratio = (1.0 - (1.0 - q_rim).cbrt()).clamp(0.0, 0.99);
        let ns = self.spec.noise_scale;
        let fn_meas = (fn_true + ns * sc.force_ref() * 0.04 * self.prng.next_student_t(3)).max(0.0);
        let ft_meas = [ft_true[0] + ns * sc.force_ref() * 0.03 * self.prng.next_student_t(3),
                       ft_true[1] + ns * sc.force_ref() * 0.03 * self.prng.next_student_t(3)];
        let (b, raw_t) = (self.spec.beta_gl3, [fn_true, ft_true[0], ft_true[1]]);
        let mut c = [0.0; 3];
        for (r, slot) in c.iter_mut().enumerate() {
            let clean = b[r][0] * raw_t[0] + b[r][1] * raw_t[1] + b[r][2] * raw_t[2];
            *slot = clean + 0.008 * clean.abs() * self.prng.next_student_t(3);
        }
        let tactile = TactileSample {
            c_norm: c[0].max(0.0), c_shear: [c[1], c[2]], edge_ratio,
            hf_energy: 0.05 + 4.8 * edge_ratio.powi(3) + 0.01 * self.prng.next_f64(),
            lf_energy: 1.0 + 0.15 * (fn_true / sc.force_ref().max(1e-12)),
        };
        ControlStepInput {
            dt: sc.t_ref, pos_t: self.pos_t,
            vel_t: [self.vel_t[0] + ns * sc.vel_ref() * 0.02 * self.prng.next_normal(),
                    self.vel_t[1] + ns * sc.vel_ref() * 0.02 * self.prng.next_normal()],
            target_pos_t: t_pos, target_vel_t: t_vel, indent_n: self.indent_n.max(0.0),
            vel_n: self.vel_n, target_force_n: t_fn, meas_force_n: fn_meas, meas_force_t: ft_meas,
            temperature_c: self.temp_c, tactile, contact_active: u8::from(self.indent_n > 0.0),
        }
    }

    pub fn step(&mut self, cmd_fn: f64, cmd_ft: [f64; 2]) -> HiddenStepDiag {
        let (sc, f_ref) = (self.spec.scale, self.spec.scale.force_ref());
        self.lag_n[self.lag_head] = cmd_fn.clamp(0.0, 0.8 * f_ref);
        self.lag_t[self.lag_head] = [cmd_ft[0].clamp(-0.6 * f_ref, 0.6 * f_ref), cmd_ft[1].clamp(-0.6 * f_ref, 0.6 * f_ref)];
        let (mu_core, _, stiff_eff, active_lag) = current_hidden_params(&self.spec, self.step_idx, self.plastic_indent);
        let (r_idx, bl) = ((self.lag_head + LAG_BUF_LEN - active_lag.min(LAG_BUF_LEN - 1)) % LAG_BUF_LEN, self.spec.backlash_ratio * f_ref);
        let (act_fn, act_ft_raw) = (self.lag_n[r_idx], self.lag_t[r_idx]);
        self.lag_head = (self.lag_head + 1) % LAG_BUF_LEN;
        let act_ft = [
            if act_ft_raw[0].abs() > bl { act_ft_raw[0] - bl * act_ft_raw[0].signum() } else { 0.0 },
            if act_ft_raw[1].abs() > bl { act_ft_raw[1] - bl * act_ft_raw[1].signum() } else { 0.0 },
        ];
        let (fn_res, sub_dt, p_scale) = (0.0_f64, sc.t_ref / 5.0, sc.m_ref * sc.vel_ref());
        let (mut peak_stress, mut last_fn) = (0.0_f64, fn_res);
        for _ in 0..5 {
            let fn_res = normal_force_mooney(&self.spec, self.indent_n, self.plastic_indent, stiff_eff);
            last_fn = fn_res;
            let f_visc = step_oustaloup_creep(&self.spec, self.vel_n, self.temp_c, sub_dt, &mut self.oust_mem);
            self.vel_n = (self.vel_n + (act_fn - fn_res - f_visc) / sc.m_ref * sub_dt).clamp(-2.0 * sc.vel_ref(), 2.0 * sc.vel_ref());
            self.indent_n = (self.indent_n + self.vel_n * sub_dt).clamp(0.0, 0.25 * sc.l_ref);
            let f_fric = step_lugre_rsf(&self.spec, fn_res, mu_core, sub_dt, self.vel_t, &mut self.rsf_theta, &mut self.lugre_z);
            let ext = if self.spec.kind == EpisodeKind::Kill1Oil && self.step_idx >= self.spec.event_step { [0.032 * f_ref, 0.012 * f_ref] }
                else if self.spec.kind == EpisodeKind::Kill3LagSpike && self.step_idx >= self.spec.event_step { [-0.18 * stiff_eff * sc.stiff_ref() * self.pos_t[0], 0.0] }
                else { [0.003 * f_ref, 0.0] };
            for ax in 0..2 {
                let (dp_ext, dp_fric) = (((act_ft[ax] + ext[ax]) * sub_dt / p_scale * REFLUX_SCALE).round() as i128, (f_fric[ax] * sub_dt / p_scale * REFLUX_SCALE).round() as i128);
                self.p_ext_i128[ax] = self.p_ext_i128[ax].wrapping_add(dp_ext);
                self.p_env_i128[ax] = self.p_env_i128[ax].wrapping_add(dp_fric);
                self.p_body_i128[ax] = self.p_body_i128[ax].wrapping_add(dp_ext).wrapping_sub(dp_fric);
                self.vel_t[ax] = ((self.p_body_i128[ax] as f64 / REFLUX_SCALE) * sc.vel_ref()).clamp(-3.0 * sc.vel_ref(), 3.0 * sc.vel_ref());
                self.pos_t[ax] += self.vel_t[ax] * sub_dt;
            }
            let s_ratio = (fn_res * fn_res + 3.0 * (f_fric[0] * f_fric[0] + f_fric[1] * f_fric[1])).sqrt() / (self.spec.yield_force_ratio * f_ref).max(1e-12);
            peak_stress = peak_stress.max(s_ratio);
            if s_ratio > 1.0 { self.plastic_indent += 0.004 * (s_ratio - 1.0) * sc.l_ref * 0.2; }
            self.wear_cum += self.spec.drift_rate * (self.vel_t[0].hypot(self.vel_t[1]) / sc.vel_ref().max(1e-12)) * 0.2;
            self.temp_c += 0.02 * ((f_fric[0] * self.vel_t[0] + f_fric[1] * self.vel_t[1]).abs() / (sc.energy_ref() / sc.t_ref).max(1e-12)) * 0.2;
        }
        let (t_pos, t_vel, t_fn) = target_trajectory(&self.spec, self.step_idx);
        let err = (self.pos_t[0] - t_pos[0]).hypot(self.pos_t[1] - t_pos[1]) / sc.l_ref;
        let slip_v = (self.vel_t[0] - t_vel[0]).hypot(self.vel_t[1] - t_vel[1]) / sc.vel_ref();
        let dir_align = (1.0 - (err * sc.l_ref) / (2.0 * t_pos[0].hypot(t_pos[1]).max(0.05 * sc.l_ref))).clamp(0.0, 1.0);
        let fn_track = (last_fn / t_fn.min(0.55 * self.spec.yield_force_ratio * f_ref).max(1e-9)).clamp(0.0, 1.0);
        let oil_pre = self.spec.kind == EpisodeKind::Kill1Oil && self.step_idx + 28 >= self.spec.event_step && self.step_idx < self.spec.event_step;
        self.step_idx += 1;
        HiddenStepDiag {
            tracking_err_norm: err, slip_vel_norm: slip_v, stress_ratio: peak_stress,
            fn_track_ratio: fn_track, dir_align_prod: dir_align,
            oil_precursor_active: oil_pre, macro_slip_now: slip_v > 0.08,
        }
    }
}
