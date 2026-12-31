//! Scale-free Buckingham-Pi configuration & module ablation flags (K7, GS-4, GS-5).

use crate::params::CalibratedParams;

/// Characteristic SI reference scales for exact Buckingham-Pi RG invariance.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScaleConfig {
    pub m_ref: f64,
    pub l_ref: f64,
    pub t_ref: f64,
    pub temp_ref_k: f64,
}

impl ScaleConfig {
    pub const fn nominal() -> Self {
        Self { m_ref: 1.0, l_ref: 0.01, t_ref: 0.001, temp_ref_k: 298.15 }
    }
    pub fn force_ref(&self) -> f64 { self.m_ref * self.l_ref / (self.t_ref * self.t_ref) }
    pub fn vel_ref(&self) -> f64 { self.l_ref / self.t_ref }
    pub fn stiff_ref(&self) -> f64 { self.m_ref / (self.t_ref * self.t_ref) }
    pub fn damp_ref(&self) -> f64 { self.m_ref / self.t_ref }
    pub fn energy_ref(&self) -> f64 { self.m_ref * self.l_ref * self.l_ref / (self.t_ref * self.t_ref) }

    pub fn scaled(&self, a_m: f64, a_l: f64, a_t: f64) -> Self {
        Self {
            m_ref: self.m_ref * a_m,
            l_ref: self.l_ref * a_l,
            t_ref: self.t_ref * a_t,
            temp_ref_k: self.temp_ref_k,
        }
    }
}

/// Orthogonal puzzle ablation switches (GS-4 — includes Mod 5 ContactSolver!).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AblationFlags {
    pub enable_m1_tactile: bool,
    pub enable_m2_probing: bool,
    pub enable_m3_drift_abf: bool,
    pub enable_m4_oustaloup: bool,
    pub enable_m5_solver: bool,
    pub enable_m6_tank_guard: bool,
    pub enable_m7_m8_topo_hom: bool,
}

impl AblationFlags {
    pub const fn all() -> Self {
        Self {
            enable_m1_tactile: true,
            enable_m2_probing: true,
            enable_m3_drift_abf: true,
            enable_m4_oustaloup: true,
            enable_m5_solver: true,
            enable_m6_tank_guard: true,
            enable_m7_m8_topo_hom: true,
        }
    }
}

/// Dimensionless core configuration (all ratios are Buckingham-Pi invariant).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoreConfig {
    pub scale: ScaleConfig,
    pub ablation: AblationFlags,
    /// Dimensionless homotopy parameter s in [0, 1] (0 = hard passive).
    pub homotopy_s: f64,
    pub mu_prior: f64,
    pub oustaloup_alpha: f64,
    /// Dimensionless natural frequency omega_n * T_ref & damping ratio zeta (K7).
    pub omega_n_nd: f64,
    pub damping_zeta: f64,
    pub tank_init_ratio: f64,
    pub tank_min_ratio: f64,
    pub tank_max_ratio: f64,
    pub params: CalibratedParams,
}

impl CoreConfig {
    pub const fn nominal() -> Self {
        let p = CalibratedParams::nominal();
        Self {
            scale: ScaleConfig::nominal(),
            ablation: AblationFlags::all(),
            homotopy_s: 0.0,
            mu_prior: p.mu_prior,
            oustaloup_alpha: p.oustaloup_alpha,
            omega_n_nd: p.omega_n_nd,
            damping_zeta: p.damping_zeta,
            tank_init_ratio: 0.55,
            tank_min_ratio: 0.004,
            tank_max_ratio: 0.80,
            params: p,
        }
    }

    /// Construct a `CoreConfig` with synchronized `CalibratedParams` (fail-closed bounds).
    pub fn with_params(params: CalibratedParams) -> Option<Self> {
        if !params.validate_bounds() { return None; }
        let mut cfg = Self::nominal();
        cfg.mu_prior = params.mu_prior;
        cfg.oustaloup_alpha = params.oustaloup_alpha;
        cfg.omega_n_nd = params.omega_n_nd;
        cfg.damping_zeta = params.damping_zeta;
        cfg.params = params;
        Some(cfg)
    }
}
