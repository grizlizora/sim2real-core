//! Mod 3: W_diss — Regularized arcsinh Rate-and-State Friction RSF(theta) ONLY.
//! LuGre bristle z_b is strictly pruned per M5 (zero double dissipation).
//! Exact overflow-free log-domain asinh(exp(z)) prevents exponent clamping saturation!

#[derive(Debug, Clone, Copy)]
pub struct RsfModel {
    pub a_direct: f64,
    pub b_aging: f64,
    pub d_c: f64,
    pub v_ref: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RsfEval {
    pub force_t: [f64; 2],
    pub mu_eff: f64,
    pub diss_power: f64,
    pub stribeck_neg_slope: f64,
    pub jac_mu: [f64; 2],
}

impl RsfModel {
    pub const fn nominal() -> Self {
        Self { a_direct: 0.018, b_aging: 0.026, d_c: 0.006, v_ref: 0.008 }
    }

    /// Exact exponential integrator for d(theta)/dt = 1 - (|v| / D_c) * theta >= 0.
    pub fn step_aging(&self, theta_age: f64, vel_t: [f64; 2], dt_nd: f64) -> f64 {
        let spd = vel_t[0].hypot(vel_t[1]);
        let rate = spd / self.d_c.max(1e-9);
        let next = if rate * dt_nd < 1e-6 {
            theta_age + dt_nd * (1.0 - rate * theta_age)
        } else {
            let decay = (-rate * dt_nd).exp();
            theta_age * decay + (1.0 - decay) / rate
        };
        next.clamp(1e-6, 1.0e4)
    }

    /// Evaluate regularized arcsinh RSF(theta) wrench W_diss (dimensionless).
    /// Uses exact asymptotic asinh(e^z) = z + ln(2) + e^{-2z}/4 for z > 18 (zero saturation!).
    pub fn evaluate(
        &self, fn_normal: f64, vel_t: [f64; 2], theta_age: f64, mu_0: f64, v_reg_s: f64,
    ) -> RsfEval {
        let fn_pos = fn_normal.max(0.0);
        let spd = vel_t[0].hypot(vel_t[1]);
        let a = self.a_direct.max(1e-4);
        let b = self.b_aging.max(0.0);
        let v_reg = v_reg_s.max(1e-5);
        let state_term = b * (1.0 + (self.v_ref * theta_age.max(0.0)) / self.d_c.max(1e-9)).ln();
        let x_exp = (mu_0.clamp(0.05, 2.0) + state_term) / a;
        let (mu_eff, dmu_dmu0) = if spd <= 1e-15 {
            (0.0, 0.0)
        } else {
            let z = (spd / (2.0 * v_reg)).ln() + x_exp;
            if z > 18.0 {
                // Exact asymptotic to 1e-16 without exp overflow or clamping saturation!
                let em2z = (-2.0 * z).exp();
                (a * (z + core::f64::consts::LN_2 + 0.25 * em2z), 1.0 - 0.5 * em2z)
            } else {
                let arg = z.exp();
                (a * arg.asinh(), arg / (1.0 + arg * arg).sqrt())
            }
        };
        let dir = if spd > 1e-12 { [vel_t[0] / spd, vel_t[1] / spd] } else { [0.0, 0.0] };
        let f_mag = mu_eff * fn_pos;
        let force_t = [-f_mag * dir[0], -f_mag * dir[1]];
        let diss_power = (f_mag * spd).max(0.0);
        let neg_slope = if b > a { fn_pos * (b - a) / (spd + self.v_ref) } else { 0.0 };
        let jac_mu = [-fn_pos * dmu_dmu0 * dir[0], -fn_pos * dmu_dmu0 * dir[1]];
        RsfEval { force_t, mu_eff, diss_power, stribeck_neg_slope: neg_slope, jac_mu }
    }
}
