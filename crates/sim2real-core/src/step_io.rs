//! Buckingham-Pi boundary conversion, RG-invariant SensorTier, exact dt_nd semigroup & Hertz arrest.
use crate::config::ScaleConfig;
use crate::contracts::{ControlStepInput, ControlStepOutput, TactileSample, WrenchSplit};

/// Sensor observability tier for real hardware & offline replay (B1/B3).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SensorTier { Sot0FtOnly = 0, Sot1FtEncoder = 1, Sot2FullTactile = 2 }

#[inline]
fn tier_from_channels(indent: f64, t: &TactileSample) -> SensorTier {
    let has_tactile = t.c_norm.abs() > 1e-12 || t.c_shear[0].abs() > 1e-12
        || t.c_shear[1].abs() > 1e-12 || t.edge_ratio > 1e-9 || t.hf_energy > 1e-9;
    if has_tactile { SensorTier::Sot2FullTactile }
    else if indent > 1e-12 { SensorTier::Sot1FtEncoder }
    else { SensorTier::Sot0FtOnly }
}

/// Detect scale-free sensor observability tier normalized by `sc.l_ref` / `sc.force_ref()`.
#[inline]
pub fn detect_sensor_tier_scaled(inp: &ControlStepInput, sc: ScaleConfig) -> SensorTier {
    let fin = |x: f64| if x.is_finite() { x } else { 0.0 };
    let (l_ref, f_ref) = (sc.l_ref.max(1e-30), sc.force_ref().max(1e-30));
    let t = TactileSample {
        c_norm: fin(inp.tactile.c_norm) / f_ref,
        c_shear: [fin(inp.tactile.c_shear[0]) / f_ref, fin(inp.tactile.c_shear[1]) / f_ref],
        edge_ratio: fin(inp.tactile.edge_ratio), hf_energy: fin(inp.tactile.hf_energy), lf_energy: fin(inp.tactile.lf_energy),
    };
    tier_from_channels((fin(inp.indent_n) / l_ref).max(0.0), &t)
}

#[inline] pub fn detect_sensor_tier(inp: &ControlStepInput) -> SensorTier { detect_sensor_tier_scaled(inp, ScaleConfig::nominal()) }

/// Smooth zero-heap sub-step count for multi-rate logs (`dt_nd / 5.0` ceiling in `1..=20`).
#[inline]
pub fn substeps_for_dt(dt_s: f64, t_ref: f64) -> usize {
    let dt_clean = if dt_s.is_finite() { dt_s } else { t_ref };
    let dt_nd = (dt_clean / t_ref.max(1e-30)).clamp(0.1, 100.0);
    ((dt_nd / 5.0).ceil() as usize).clamp(1, 20)
}

/// Exact continuous-time EMA semigroup `1 - (1 - a1)^dt_nd` with bit-exact `dt_nd == 1.0` fast path.
#[inline]
pub(crate) fn ema_alpha_dt(a1: f64, dt_nd: f64) -> f64 {
    let a = a1.clamp(0.0, 1.0 - 1e-12);
    if (dt_nd - 1.0).abs() <= 1e-12 { a } else { -((dt_nd.max(0.0) * (-a).ln_1p()).exp_m1()) }
}

/// Exact ZOH leaky-integrator semigroup `(g1^dt_nd, (1 - g1^dt_nd)/(1 - g1))` (bit-exact at `dt_nd == 1.0`).
#[inline]
pub(crate) fn zoh_decay(g1: f64, dt_nd: f64) -> (f64, f64) {
    let g = g1.clamp(1e-9, 1.0 - 1e-12);
    if (dt_nd - 1.0).abs() <= 1e-12 { (g, 1.0) }
    else { let em1 = (dt_nd.max(0.0) * g.ln()).exp_m1(); (1.0 + em1, -em1 / (1.0 - g)) }
}

#[derive(Debug, Clone, Copy)]
pub struct StepInputNd {
    pub dt: f64, pub pos_t: [f64; 2], pub raw_vel_t: [f64; 2],
    pub tgt_pos_t: [f64; 2], pub tgt_vel_t: [f64; 2],
    pub indent_n: f64, pub vel_n: f64, pub tgt_fn: f64,
    pub meas_fn: f64, pub meas_ft: [f64; 2],
    pub tactile_nd: TactileSample, pub active: bool, pub tier: SensorTier,
}

impl StepInputNd {
    pub fn from_si(inp: &ControlStepInput, sc: ScaleConfig) -> Self {
        let fin = |x: f64| if x.is_finite() { x } else { 0.0 };
        let (f_ref, l_ref, v_ref, t_ref) = (sc.force_ref().max(1e-30), sc.l_ref.max(1e-30), sc.vel_ref().max(1e-30), sc.t_ref.max(1e-30));
        let (indent_n, meas_fn) = ((fin(inp.indent_n) / l_ref).max(0.0), (fin(inp.meas_force_n) / f_ref).max(0.0));
        let tactile_nd = TactileSample {
            c_norm: (fin(inp.tactile.c_norm) / f_ref).max(0.0),
            c_shear: [fin(inp.tactile.c_shear[0]) / f_ref, fin(inp.tactile.c_shear[1]) / f_ref],
            edge_ratio: fin(inp.tactile.edge_ratio), hf_energy: fin(inp.tactile.hf_energy).max(0.0), lf_energy: fin(inp.tactile.lf_energy).max(0.0),
        };
        let dt_si = if inp.dt.is_finite() && inp.dt > 0.0 { inp.dt } else { t_ref };
        Self {
            dt: (dt_si / t_ref).clamp(0.1, 10.0),
            pos_t: [fin(inp.pos_t[0]) / l_ref, fin(inp.pos_t[1]) / l_ref],
            raw_vel_t: [fin(inp.vel_t[0]) / v_ref, fin(inp.vel_t[1]) / v_ref],
            tgt_pos_t: [fin(inp.target_pos_t[0]) / l_ref, fin(inp.target_pos_t[1]) / l_ref],
            tgt_vel_t: [fin(inp.target_vel_t[0]) / v_ref, fin(inp.target_vel_t[1]) / v_ref],
            indent_n, vel_n: fin(inp.vel_n) / v_ref, tgt_fn: (fin(inp.target_force_n) / f_ref).max(0.0),
            meas_fn, meas_ft: [fin(inp.meas_force_t[0]) / f_ref, fin(inp.meas_force_t[1]) / f_ref],
            tier: tier_from_channels(indent_n, &tactile_nd), tactile_nd,
            active: inp.contact_active != 0 && (indent_n > 0.0 || meas_fn > 0.0),
        }
    }
}

/// Predictive Hertz-Hamilton 3/5-law energy arrest + soft-landing + leaky nociceptor barrier.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn hertz_hamilton_slew(
    prev_fn: &mut f64, arrest_env: &mut f64, fn_safe: f64, frag_cap: f64, vm_factor: f64,
    meas_fn: f64, _cons_fn: f64, cons_kt: f64, meas_ft: [f64; 2], indent_nd: f64, vel_n: f64,
    bw_scale: f64, _chi_pre: f64, l2_excess: f64, l1_slack: f64, probing_active: bool, slew_dn_up: f64, dt_nd: f64,
) -> f64 {
    let (fn_eff, vn_pos, d_eff) = (meas_fn.max(1e-6), vel_n.max(0.0), indent_nd.max(0.005));
    let e_pk = 0.4 * fn_eff * indent_nd + 0.5 * vn_pos * vn_pos + (*prev_fn - fn_eff).max(0.0) * vn_pos * 1.5;
    let k_eff = (fn_eff / (d_eff * d_eff.sqrt())).max(0.25 * cons_kt.max(0.04) / d_eff.sqrt()).clamp(0.1, 60.0);
    let f_pk = fn_eff.max(k_eff.powf(0.4) * (2.5 * e_pk).powf(0.6));
    let rho_ham = (f_pk * f_pk + 3.0 * (meas_ft[0] * meas_ft[0] + meas_ft[1] * meas_ft[1])).sqrt() / ((frag_cap / vm_factor.max(0.42)).max(0.025) + 1e-9);
    let rho_eff = (rho_ham - 0.92).clamp(0.0, 1.0) * (1.0 - l2_excess);
    *arrest_env = (*arrest_env * zoh_decay(0.96, dt_nd).0).max(rho_eff);
    let fn_tgt = (fn_safe * (1.0 - 0.40 * *arrest_env).clamp(0.55, 1.0) - (0.04 * cons_kt.max(0.04).sqrt()).min(0.06) * bw_scale * vn_pos).clamp(0.010, 0.30);
    let aw = (*arrest_env).max((l1_slack / 0.025).clamp(0.0, 1.0));
    let dn_dn = ((-0.005 + 0.003 * l2_excess) * (1.0 - aw) - 0.014 * aw) * dt_nd;
    let dn_up = ((if probing_active { 0.005 } else { slew_dn_up } + 0.008 * l2_excess) * (1.0 - 0.65 * aw)) * dt_nd;
    *prev_fn = (*prev_fn + (fn_tgt - *prev_fn).clamp(dn_dn, dn_up)).clamp(0.010, 0.30);
    *prev_fn
}

/// Convert dimensionless control quantities back to SI units at the U5 boundary (zero passivity clamp leak).
#[allow(clippy::too_many_arguments)]
pub fn pack_output_si(
    sc: ScaleConfig, active: bool, cmd_fn_nd: f64, cmd_ft_nd: [f64; 2],
    cons_n: f64, diss_t: [f64; 2], mem_n: f64, mem_t: [f64; 2], res_perp: [f64; 4],
    chi_precursor: f64, yield_index: f64, abf_index: f64, ep2_kappa: f64,
    probing_active: bool, lex_level: u8, passivity_viol_nd: f64,
) -> ControlStepOutput {
    let (f_ref, e_ref) = (sc.force_ref(), sc.energy_ref());
    let (out_fn, out_ft) = if active { (cmd_fn_nd.clamp(0.0, 0.30) * f_ref, [cmd_ft_nd[0] * f_ref, cmd_ft_nd[1] * f_ref]) } else { (0.0, [0.0, 0.0]) };
    let z = |v: f64| if active { v * f_ref } else { 0.0 };
    ControlStepOutput {
        cmd_force_n: out_fn, cmd_force_t: out_ft,
        wrench: WrenchSplit { cons_n: z(cons_n), diss_t: [z(diss_t[0]), z(diss_t[1])], mem_n: z(mem_n), mem_t: [z(mem_t[0]), z(mem_t[1])], res_perp: [z(res_perp[0]), z(res_perp[1]), z(res_perp[2]), z(res_perp[3])] },
        chi_precursor, yield_index, abf_index, ep2_kappa, probing_active: u8::from(probing_active), lex_level, passivity_violation: passivity_viol_nd * e_ref,
    }
}
