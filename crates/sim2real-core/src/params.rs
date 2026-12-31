//! CalibratedParams: 22 dimensionless physical/control parameters extracted into a single
//! `#[repr(C)]` struct with canonical `nominal()` defaults & passivity/convexity bounds.

/// 22 dimensionless physical & control parameters (zero heap, zero external deps).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibratedParams {
    // Config / base impedance & Oustaloup (5)
    pub omega_n_nd: f64,
    pub damping_zeta: f64,
    pub mu_prior: f64,
    pub oustaloup_alpha: f64,
    pub oust_gain_t: f64,
    // Step laws: Cauchy-PE & Hurwitz allostatic integrator (6)
    pub mu_pe_vref_scale: f64,
    pub mu_base_gain: f64,
    pub mu_m3_gain: f64,
    pub ff_base_gain: f64,
    pub ff_l2_atten: f64,
    pub ki_base: f64,
    // Safety drift guard & Coulomb cone (4)
    pub omega_m3_boost: f64,
    pub ft_cone_scale: f64,
    pub l2_fn_boost: f64,
    pub l2_kd_brake: f64,
    // M2 Joseph-Kalman prober (2)
    pub p_frag_mid: f64,
    pub m2_indent_gate: f64,
    // M1 Cattaneo-Mindlin MAD-CUSUM precursor (2)
    pub cusum_decay: f64,
    pub cusum_k: f64,
    // Step IO slew + Conservative Hertz + RSF direct effect (3)
    pub slew_dn_up: f64,
    pub k_hertz: f64,
    pub rsf_a_direct: f64,
}

impl CalibratedParams {
    /// Canonical calibrated nominal defaults with M2 rigid-contact gate.
    pub const fn nominal() -> Self {
        Self {
            omega_n_nd: 0.235,
            damping_zeta: 0.56,
            mu_prior: 0.55,
            oustaloup_alpha: 0.35,
            oust_gain_t: 0.14,
            mu_pe_vref_scale: 0.35,
            mu_base_gain: 0.28,
            mu_m3_gain: 0.45,
            ff_base_gain: 0.88,
            ff_l2_atten: 0.55,
            ki_base: 0.0022,
            omega_m3_boost: 0.25,
            ft_cone_scale: 1.35,
            l2_fn_boost: 1.25,
            l2_kd_brake: 0.45,
            p_frag_mid: 0.58,
            m2_indent_gate: 0.0004,
            cusum_decay: 0.86,
            cusum_k: 1.20,
            slew_dn_up: 0.004,
            k_hertz: 3.8,
            rsf_a_direct: 0.018,
        }
    }

    /// Ordered canonical (name, value) table for deterministic JSON / SHA-256 verification.
    pub fn as_named_pairs(&self) -> [(&'static str, f64); 22] {
        [
            ("cusum_decay", self.cusum_decay),
            ("cusum_k", self.cusum_k),
            ("damping_zeta", self.damping_zeta),
            ("ff_base_gain", self.ff_base_gain),
            ("ff_l2_atten", self.ff_l2_atten),
            ("ft_cone_scale", self.ft_cone_scale),
            ("k_hertz", self.k_hertz),
            ("ki_base", self.ki_base),
            ("l2_fn_boost", self.l2_fn_boost),
            ("l2_kd_brake", self.l2_kd_brake),
            ("m2_indent_gate", self.m2_indent_gate),
            ("mu_base_gain", self.mu_base_gain),
            ("mu_m3_gain", self.mu_m3_gain),
            ("mu_pe_vref_scale", self.mu_pe_vref_scale),
            ("mu_prior", self.mu_prior),
            ("omega_m3_boost", self.omega_m3_boost),
            ("omega_n_nd", self.omega_n_nd),
            ("oust_gain_t", self.oust_gain_t),
            ("oustaloup_alpha", self.oustaloup_alpha),
            ("p_frag_mid", self.p_frag_mid),
            ("rsf_a_direct", self.rsf_a_direct),
            ("slew_dn_up", self.slew_dn_up),
        ]
    }

    /// Fail-closed passivity, convexity, & delay-stability physical bounds check.
    pub fn validate_bounds(&self) -> bool {
        let in_rng = |v: f64, lo: f64, hi: f64| v.is_finite() && v >= lo && v <= hi;
        in_rng(self.omega_n_nd, 0.05, 0.60)
            && in_rng(self.damping_zeta, 0.25, 2.00)
            && in_rng(self.mu_prior, 0.08, 1.40)
            && in_rng(self.oustaloup_alpha, 0.05, 0.95)
            && in_rng(self.oust_gain_t, 0.0, 0.60)
            && in_rng(self.mu_pe_vref_scale, 0.05, 2.00)
            && in_rng(self.mu_base_gain, 0.01, 1.50)
            && in_rng(self.mu_m3_gain, 0.0, 2.00)
            && in_rng(self.ff_base_gain, 0.0, 1.20)
            && in_rng(self.ff_l2_atten, 0.0, 1.00)
            && in_rng(self.ki_base, 0.0, 0.02)
            && in_rng(self.omega_m3_boost, 0.0, 0.80)
            && in_rng(self.ft_cone_scale, 0.50, 2.50)
            && in_rng(self.l2_fn_boost, 0.0, 3.00)
            && in_rng(self.l2_kd_brake, 0.0, 2.00)
            && in_rng(self.p_frag_mid, 0.15, 2.00)
            && in_rng(self.m2_indent_gate, 1e-6, 0.05)
            && in_rng(self.cusum_decay, 0.50, 0.99)
            && in_rng(self.cusum_k, 0.20, 4.00)
            && in_rng(self.slew_dn_up, 0.0005, 0.03)
            && in_rng(self.k_hertz, 0.20, 20.0)
            && in_rng(self.rsf_a_direct, 0.001, 0.20)
    }
}

impl Default for CalibratedParams {
    fn default() -> Self { Self::nominal() }
}
