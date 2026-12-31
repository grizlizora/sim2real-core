//! U5 Single Source of Truth SI-unit physical contracts.
//! Strictly 31 f64 scalars (248 bytes) per ContactState, zero heap in hot path.

/// Core per-contact state: exactly 31 f64 scalars (248 bytes, L1-cache resident).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactState {
    pub pga_q: [f64; 8],        // Mod 1: 8D Even-PGA unit dual quaternion
    pub gap_n: f64,             // Signed normal gap g_n [m] (<= 0 in contact)
    pub vel_n: f64,             // Normal contact velocity v_n [m/s]
    pub vel_t: [f64; 2],        // Tangential contact slip velocity v_t [m/s]
    pub theta_age: f64,         // Mod 3: RSF aging theta [s] (NO LuGre z_b per M5)
    pub oust_n: [f64; 4],       // Mod 4: Zero-DC Oustaloup N=4 normal states
    pub oust_t: [f64; 4],       // Mod 4: Zero-DC Oustaloup N=4 tangential states
    pub psi_damage: [f64; 2],   // Unified M1<->M3 Lemaitre log-damage >= 0
    pub wear: f64,              // M3 slow drift: wear W >= 0
    pub delta_temp: f64,        // M3 slow drift: temperature rise Delta T [K]
    pub plastic_strain: f64,    // M3 slow drift: cumulative plastic strain phi >= 0
    pub chi_precursor: f64,     // Mod 6a: Calibration-invariant slip precursor
    pub alpha_hertz: f64,       // Mod 6a: Hertz-Hamilton yield exponent alpha_H
    pub mu_hat: f64,            // Online effective friction estimate
    pub stiff_hat: f64,         // Online effective normal stiffness [N/m]
    pub tank_energy: f64,       // Mod 7: Port-Hamiltonian Energy Tank T [J]
}

impl ContactState {
    pub const fn new_at_rest(mu_init: f64, stiff_init: f64, tank_init: f64, theta_init: f64) -> Self {
        Self {
            pga_q: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            gap_n: 0.0, vel_n: 0.0, vel_t: [0.0, 0.0], theta_age: theta_init,
            oust_n: [0.0; 4], oust_t: [0.0; 4], psi_damage: [0.0; 2],
            wear: 0.0, delta_temp: 0.0, plastic_strain: 0.0,
            chi_precursor: 0.0, alpha_hertz: 1.5,
            mu_hat: mu_init, stiff_hat: stiff_init, tank_energy: tank_init,
        }
    }

    pub fn is_valid(&self) -> bool {
        let scalars = [
            self.gap_n, self.vel_n, self.vel_t[0], self.vel_t[1], self.theta_age,
            self.psi_damage[0], self.psi_damage[1], self.wear, self.delta_temp,
            self.plastic_strain, self.chi_precursor, self.alpha_hertz,
            self.mu_hat, self.stiff_hat, self.tank_energy,
        ];
        scalars.iter().all(|v| v.is_finite())
            && self.pga_q.iter().all(|v| v.is_finite())
            && self.oust_n.iter().all(|v| v.is_finite())
            && self.oust_t.iter().all(|v| v.is_finite())
            && self.psi_damage[0] >= 0.0 && self.psi_damage[1] >= 0.0
            && self.theta_age >= 0.0 && self.tank_energy >= 0.0
    }

    pub fn integrity_factor(&self) -> f64 {
        (-0.5 * (self.psi_damage[0] + self.psi_damage[1]).max(0.0)).exp()
    }
}

/// Exact 4-way orthogonal wrench split W_cons perp W_diss perp W_mem perp W_res.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WrenchSplit {
    pub cons_n: f64,
    pub diss_t: [f64; 2],
    pub mem_n: f64,
    pub mem_t: [f64; 2],
    pub res_perp: [f64; 4],
}

/// Uncalibrated vector tactile sensor sample (unknown anisotropic gain beta_j).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TactileSample {
    pub c_norm: f64,
    pub c_shear: [f64; 2],
    pub edge_ratio: f64,
    pub hf_energy: f64,
    pub lf_energy: f64,
}

/// Single 1 kHz step input in SI units (U5 boundary).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ControlStepInput {
    pub dt: f64,
    pub pos_t: [f64; 2],
    pub vel_t: [f64; 2],
    pub target_pos_t: [f64; 2],
    pub target_vel_t: [f64; 2],
    pub indent_n: f64,
    pub vel_n: f64,
    pub target_force_n: f64,
    pub meas_force_n: f64,
    pub meas_force_t: [f64; 2],
    pub temperature_c: f64,
    pub tactile: TactileSample,
    pub contact_active: u8,
}

/// Single 1 kHz step output in SI units (U5 boundary).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ControlStepOutput {
    pub cmd_force_n: f64,
    pub cmd_force_t: [f64; 2],
    pub wrench: WrenchSplit,
    pub chi_precursor: f64,
    pub yield_index: f64,
    pub abf_index: f64,
    pub ep2_kappa: f64,
    pub probing_active: u8,
    pub lex_level: u8,
    pub passivity_violation: f64,
}
