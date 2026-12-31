//! 1 kHz zero-heap step orchestrator integrating all 8 orthogonal modules (M5 + M1-M8).
//! Lightweight Copy CoreController (< 2048 B), multi-rate separation, exact dt_nd semigroup.

use crate::{
    config::CoreConfig, conservative::ConservativeModel, contact_solver::ContactSolver,
    contracts::{ContactState, ControlStepInput, ControlStepOutput}, even_pga::EvenPga,
    homotopy_m8::homotopy_v_reg, load_redistribution::SectorHeteroCache, oustaloup_wlf::OustaloupWlf,
    probing_m2::{MicroProberM2, ProbingM2Out}, residual_tank::ResidualTank, rsf_friction::RsfModel,
    safety_drift::SafetyDriftGuard,
    step_io::{ema_alpha_dt, hertz_hamilton_slew, pack_output_si, substeps_for_dt, SensorTier, StepInputNd},
    step_laws::{compute_active_tangential, update_mu_cauchy_pe},
    tactile_m1::{TactileM1Out, TactileOperatorM1}, topology_m7::{topology_birth, topology_death, GhostPoolEntry},
};

#[derive(Debug, Clone, Copy)]
pub struct CoreController {
    pub config: CoreConfig, pub state: ContactState,
    conservative: ConservativeModel, rsf: RsfModel, oustaloup: OustaloupWlf,
    solver: ContactSolver, tactile_m1: TactileOperatorM1, prober_m2: MicroProberM2,
    residual_tank: ResidualTank, safety_guard: SafetyDriftGuard, ghost: GhostPoolEntry,
    was_active: bool, pub(crate) vel_filt_nd: [f64; 2], prev_pos_nd: [f64; 2],
    pos_init: bool, pub(crate) prev_fn_cmd_nd: f64, pub(crate) err_int_nd: [f64; 2],
    mu_coh_ema: [f64; 2], fn_filt_nd: f64, arrest_env: f64, prev_cmd_t_nd: [f64; 2],
    theta_nd: f64, chi_ctrl: f64, pub(crate) sector_cache: SectorHeteroCache,
}

impl CoreController {
    pub fn new(config: CoreConfig) -> Self {
        let (sc, p) = (config.scale, config.params);
        let state = ContactState::new_at_rest(config.mu_prior, sc.stiff_ref(), config.tank_init_ratio * sc.energy_ref(), 10.0 * sc.t_ref);
        let (mut cons, mut rsf, mut oust) = (ConservativeModel::nominal(), RsfModel::nominal(), OustaloupWlf::nominal(config.oustaloup_alpha));
        (cons.k_hertz, rsf.a_direct, oust.gain_t) = (p.k_hertz, p.rsf_a_direct, p.oust_gain_t);
        Self {
            config, state, conservative: cons, rsf, oustaloup: oust, solver: ContactSolver::new(),
            tactile_m1: TactileOperatorM1::new(), prober_m2: MicroProberM2::new(),
            residual_tank: ResidualTank::new(), safety_guard: SafetyDriftGuard::new(),
            ghost: GhostPoolEntry::default(), was_active: true, vel_filt_nd: [0.0; 2],
            prev_pos_nd: [0.0; 2], pos_init: false, prev_fn_cmd_nd: 0.024, err_int_nd: [0.0; 2],
            mu_coh_ema: [0.0; 2], fn_filt_nd: 0.024, arrest_env: 0.0, prev_cmd_t_nd: [0.0; 2],
            theta_nd: 10.0, chi_ctrl: 0.0, sector_cache: SectorHeteroCache::new(),
        }
    }

    pub fn reset(&mut self, config: CoreConfig) { *self = Self::new(config); }

    pub fn step(&mut self, inp: &ControlStepInput) -> ControlStepOutput {
        let subs = substeps_for_dt(inp.dt, self.config.scale.t_ref);
        if subs == 1 { return self.step_single(inp, None); }
        let mut sub_inp = *inp;
        sub_inp.dt = inp.dt / (subs as f64);
        let sc = self.config.scale;
        let t_c = if inp.temperature_c.is_finite() { inp.temperature_c } else { sc.temp_ref_k - 273.15 };
        let hoisted_wlf = self.oustaloup.wlf_shift_factor(t_c - (sc.temp_ref_k - 273.15));
        let (mut out, mut max_viol, mut cached) = (ControlStepOutput::default(), 0.0_f64, None);
        for k in 0..subs {
            let (o, obs) = self.step_inner(&sub_inp, Some(hoisted_wlf), if k == 0 { subs as f64 } else { 0.0 }, cached);
            (out, max_viol, cached) = (o, max_viol.max(o.passivity_violation), Some(obs));
        }
        out.passivity_violation = max_viol;
        out
    }

    pub(crate) fn step_single(&mut self, inp: &ControlStepInput, hoisted_wlf: Option<f64>) -> ControlStepOutput {
        self.step_inner(inp, hoisted_wlf, 1.0, None).0
    }

    fn step_inner(
        &mut self, inp: &ControlStepInput, hoisted_wlf: Option<f64>, dt_obs_mul: f64,
        cached_obs: Option<(TactileM1Out, ProbingM2Out)>,
    ) -> (ControlStepOutput, (TactileM1Out, ProbingM2Out)) {
        let (sc, ab, p) = (self.config.scale, self.config.ablation, self.config.params);
        let nd = StepInputNd::from_si(inp, sc);
        let a_vel = ema_alpha_dt(0.82, nd.dt);
        for i in 0..2 { self.vel_filt_nd[i] += a_vel * (nd.raw_vel_t[i] - self.vel_filt_nd[i]); }
        let (vt_nd, vt_mag) = (self.vel_filt_nd, self.vel_filt_nd[0].hypot(self.vel_filt_nd[1]));
        let (a_fn, d_fn, c_fn) = (ema_alpha_dt(0.25, nd.dt), nd.meas_fn - self.fn_filt_nd, self.fn_filt_nd.max(nd.tgt_fn).max(0.025));
        self.fn_filt_nd = if !self.pos_init { nd.meas_fn.max(nd.tgt_fn) } else { (self.fn_filt_nd + a_fn * d_fn / (1.0 + (d_fn / c_fn).powi(2))).clamp(0.0, 0.50) };
        let temp_c = if inp.temperature_c.is_finite() { inp.temperature_c } else { sc.temp_ref_k - 273.15 };
        self.state.delta_temp = temp_c - (sc.temp_ref_k - 273.15);
        let wlf_at = hoisted_wlf.unwrap_or_else(|| self.oustaloup.wlf_shift_factor(self.state.delta_temp));
        if ab.enable_m7_m8_topo_hom {
            if nd.active && !self.was_active { topology_birth(&mut self.state, &mut self.ghost, vt_nd, self.rsf.d_c, self.rsf.v_ref); self.theta_nd = self.state.theta_age; self.state.theta_age *= sc.t_ref; }
            else if !nd.active && self.was_active { topology_death(&mut self.state, &mut self.ghost); }
            else if !nd.active { self.ghost.relax_in_air(self.oustaloup.base_poles, self.oustaloup.tan_poles, wlf_at, nd.dt); }
        }
        self.was_active = nd.active;
        let dp = if self.pos_init { [nd.pos_t[0] - self.prev_pos_nd[0], nd.pos_t[1] - self.prev_pos_nd[1]] } else { [0.0; 2] };
        (self.prev_pos_nd, self.pos_init) = (nd.pos_t, true);
        self.state.pga_q = EvenPga::integrate_displacement(self.state.pga_q, dp, -nd.vel_n * nd.dt);
        (self.state.gap_n, self.state.vel_n, self.state.vel_t) = (-nd.indent_n * sc.l_ref, nd.vel_n * sc.vel_ref(), [nd.raw_vel_t[0] * sc.vel_ref(), nd.raw_vel_t[1] * sc.vel_ref()]);
        let (mut tank_nd, dt_obs) = ((self.state.tank_energy / sc.energy_ref()).clamp(0.0, self.config.tank_max_ratio), nd.dt * dt_obs_mul);
        let (m1, m2) = if let Some(obs) = cached_obs { obs } else {
            let m1 = if ab.enable_m1_tactile && nd.tier == SensorTier::Sot2FullTactile {
                self.tactile_m1.update_dt_params(&nd.tactile_nd, nd.indent_n, dp[0].hypot(dp[1]).max(vt_mag * dt_obs), dt_obs, p.cusum_decay, p.cusum_k)
            } else { TactileM1Out { alpha_hertz: 1.5, gram_gl3_ratio: 1.0, ..Default::default() } };
            (self.state.chi_precursor, self.state.alpha_hertz) = (m1.chi_precursor, m1.alpha_hertz);
            (self.state.psi_damage[0], self.state.plastic_strain) = ((self.state.psi_damage[0] + m1.delta_psi_damage).max(0.0), self.state.plastic_strain + m1.delta_psi_damage);
            let m2 = self.prober_m2.step(ab.enable_m2_probing, nd.indent_n, nd.meas_fn, vt_mag, self.chi_ctrl, m1.yield_index, tank_nd - self.config.tank_min_ratio, &p);
            self.state.stiff_hat = m2.stiff_est_nd * sc.stiff_ref();
            (m1, m2)
        };
        let d_chi = m1.chi_precursor - self.chi_ctrl;
        let a_chi = ema_alpha_dt(0.025 + (0.5 + 0.5 * (d_chi / 0.06).tanh()) * (0.24 - 0.025), nd.dt);
        self.chi_ctrl += a_chi * d_chi;
        let cons = self.conservative.evaluate_hot(nd.indent_n, self.state.integrity_factor(), m2.stiff_est_nd);
        self.theta_nd = self.rsf.step_aging(self.theta_nd, vt_nd, nd.dt);
        self.state.theta_age = self.theta_nd * sc.t_ref;
        let s_hom = if ab.enable_m7_m8_topo_hom { self.config.homotopy_s } else { 0.0 };
        let rsf = self.rsf.evaluate(cons.force_n, vt_nd, self.theta_nd, self.state.mu_hat, homotopy_v_reg(s_hom, self.rsf.v_ref));
        let oust = if ab.enable_m4_oustaloup { self.oustaloup.step_with_wlf(&mut self.state.oust_n, &mut self.state.oust_t, nd.vel_n, vt_nd, self.state.delta_temp, wlf_at, nd.dt, rsf.diss_power) } else { Default::default() };
        let cs = if ab.enable_m5_solver { self.solver.solve_contact(-nd.indent_n, -nd.vel_n, vt_nd, nd.meas_fn, self.state.mu_hat, 1.0, s_hom) } else { Default::default() };
        let (err_p, err_v) = ([nd.tgt_pos_t[0] - nd.pos_t[0], nd.tgt_pos_t[1] - nd.pos_t[1]], [nd.tgt_vel_t[0] - vt_nd[0], nd.tgt_vel_t[1] - vt_nd[1]]);
        let guard = self.safety_guard.step(self.config.omega_n_nd, self.config.damping_zeta, self.state.mu_hat, m2.stiff_est_nd, vt_nd, self.prev_cmd_t_nd, self.chi_ctrl, m1.yield_index, m2.safe_fn_ceiling_nd, m2.eta_cert, m2.active, nd.tgt_fn, rsf.stribeck_neg_slope, oust.semenov_number, tank_nd, self.config.tank_min_ratio, nd.dt, dt_obs, ab.enable_m3_drift_abf, ab.enable_m6_tank_guard, &p);
        update_mu_cauchy_pe(&mut self.state.mu_hat, &mut self.mu_coh_ema, nd.meas_fn, nd.meas_ft, vt_nd, vt_mag, self.rsf.v_ref, self.config.omega_n_nd, nd.dt, guard.abf_index, self.chi_ctrl, ab.enable_m3_drift_abf, guard.forget_veto, &p);
        let prev_fn = hertz_hamilton_slew(&mut self.prev_fn_cmd_nd, &mut self.arrest_env, guard.fn_cmd_safe_nd, guard.frag_cap_nd, guard.vm_factor, nd.meas_fn, cons.force_n, cons.tangent_stiff, nd.meas_ft, nd.indent_n, nd.vel_n, guard.bw_scale, self.chi_ctrl, guard.l2_excess, guard.l1_slack, m2.active, p.slew_dn_up, nd.dt);
        let v_exc = (vt_mag - nd.tgt_vel_t[0].hypot(nd.tgt_vel_t[1])).max(0.0);
        let cs_w = if ab.enable_m5_solver { guard.bw_scale / (1.0 + (4.0 * guard.ep2_kappa).powi(2)) * (0.02 + 0.38 * (v_exc / (v_exc + 2.0 * self.rsf.v_ref)) * cs.slip_ratio) } else { 0.0 };
        let w_diss = 0.5 + 0.5 * ((oust.mem_t[0] * vt_nd[0] + oust.mem_t[1] * vt_nd[1]) / 2e-3).tanh();
        let m4_w = if ab.enable_m4_oustaloup { guard.bw_scale * (0.35 * (1.0 - 0.65 * guard.l2_excess * (1.0 - w_diss)) + 1.80 * guard.l2_excess * w_diss) } else { 0.0 };
        let kd_q = 0.15 * guard.sigma_quiet * guard.bw_scale;
        let u_passive = [
            -guard.kd_brake_nd * vt_nd[0] - kd_q * nd.raw_vel_t[0] + cs_w * cs.imp_t[0] - m4_w * oust.mem_t[0],
            -guard.kd_brake_nd * vt_nd[1] - kd_q * nd.raw_vel_t[1] + cs_w * cs.imp_t[1] - m4_w * oust.mem_t[1],
        ];
        let u_active = compute_active_tangential(&mut self.err_int_nd, err_p, nd.tgt_vel_t, vt_nd, vt_mag, self.state.mu_hat, nd.meas_fn, self.fn_filt_nd, cs.imp_n, kd_q, self.rsf.v_ref, self.chi_ctrl, s_hom, m2.eta_cert, nd.dt, &guard, cs.slip_ratio, ab.enable_m3_drift_abf, ab.enable_m5_solver, ab.enable_m7_m8_topo_hom, &p);
        let basis = [[cons.jac_stiff, 0.0, 0.0, 0.0], [0.0, rsf.jac_mu[0], rsf.jac_mu[1], 0.0], [oust.jac_alpha_n, oust.jac_alpha_t[0], oust.jac_alpha_t[1], 0.0]];
        let cmd_fn_raw = prev_fn + if guard.unrecoverable_retreat { 0.0 } else { m2.dither_fn_nd };
        let rt = self.residual_tank.step_total_command(&mut tank_nd, self.config.tank_min_ratio, self.config.tank_max_ratio, err_p, err_v, vt_nd, u_passive, u_active, cmd_fn_raw, nd.vel_n, guard.kp_safe_nd, guard.bw_scale, guard.ft_cap_safe_nd, &basis, s_hom, guard.abf_index, nd.dt, ab.enable_m6_tank_guard, ab.enable_m7_m8_topo_hom, guard.unrecoverable_retreat);
        (self.state.tank_energy, self.prev_cmd_t_nd) = (tank_nd * sc.energy_ref(), rt.certified_cmd_t);
        (pack_output_si(sc, nd.active, rt.certified_fn, rt.certified_cmd_t, cons.force_n, rsf.force_t, oust.mem_n, oust.mem_t, rt.res_perp, m1.chi_precursor, m1.yield_index, guard.abf_index, guard.ep2_kappa, m2.active, guard.lex_level, rt.passivity_violation), (m1, m2))
    }
}
