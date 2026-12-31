//! Mod 2: W_cons — Hertz/JKR + Polyconvex Saddle-ICNN conservative normal energy.
//! Strictly T-even with EXACT closed-form antiderivative: dU/dd == force_n to 1e-14!

/// Output of conservative potential evaluation (dimensionless).
#[derive(Debug, Clone, Copy, Default)]
pub struct ConservativeEval {
    pub force_n: f64,
    pub tangent_stiff: f64,
    pub stored_energy: f64,
    pub jac_stiff: f64,
}

/// Polyconvex Saddle-ICNN parameters (all weights >= 0 => d^2 U / dd^2 >= eps_convex).
#[derive(Debug, Clone, Copy)]
pub struct ConservativeModel {
    pub k_hertz: f64,
    pub w_icnn: [f64; 3],
    pub b_icnn: [f64; 3],
    pub c_smooth: f64,
    pub eps_convex: f64,
    pub jkr_pulloff: f64,
}

impl ConservativeModel {
    pub const fn nominal() -> Self {
        Self {
            k_hertz: 3.8,
            w_icnn: [0.16, 0.11, 0.07],
            b_icnn: [0.02, 0.06, 0.14],
            c_smooth: 0.015,
            eps_convex: 1e-4,
            jkr_pulloff: 0.0015,
        }
    }

    /// Exact antiderivative of phi(u) = sqrt(u^2 + c^2) + u:
    /// Phi(u) = 0.5 * u * sqrt(u^2 + c^2) + 0.5 * c^2 * asinh(u / c) + 0.5 * u^2.
    #[inline]
    fn icnn_phi(u: f64, c: f64) -> f64 {
        (u * u + c * c).sqrt() + u
    }

    #[inline]
    fn icnn_antideriv(u: f64, c: f64) -> f64 {
        let r = (u * u + c * c).sqrt();
        0.5 * u * r + 0.5 * c * c * (u / c).asinh() + 0.5 * u * u
    }

    #[inline]
    fn eff_jkr(&self, c: f64) -> f64 {
        let mut k0 = 0.0_f64;
        for i in 0..3 {
            let bi = self.b_icnn[i];
            k0 += self.w_icnn[i].max(0.0) * (1.0 - bi / (bi * bi + c * c).sqrt());
        }
        self.jkr_pulloff.max(0.0).min(0.95 * k0 / 25.0)
    }

    /// Fast 1 kHz hot-path evaluation skipping unused 3x asinh antiderivatives (stored_energy=0).
    #[inline]
    pub fn evaluate_hot(&self, delta: f64, integrity: f64, stiff_scale: f64) -> ConservativeEval {
        let d = delta.max(0.0);
        let eff_k = (self.k_hertz * stiff_scale.max(0.01) * integrity.clamp(1e-4, 1.0)).max(1e-6);
        if d <= 0.0 {
            return ConservativeEval { force_n: 0.0, tangent_stiff: self.eps_convex, stored_energy: 0.0, jac_stiff: 0.0 };
        }
        let d_half = d.sqrt();
        let (mut f_tot, mut k_tot) = (eff_k * d * d_half + self.eps_convex * d, 1.5 * eff_k * d_half + self.eps_convex);
        let c = self.c_smooth.max(1e-6);
        for i in 0..3 {
            let wi = self.w_icnn[i].max(0.0) * eff_k;
            let (u, u0) = (d - self.b_icnn[i], -self.b_icnn[i]);
            let r = (u * u + c * c).sqrt();
            f_tot += wi * ((r + u) - Self::icnn_phi(u0, c));
            k_tot += wi * (1.0 + u / r);
        }
        let (gk, e1, e2) = (self.eff_jkr(c) * eff_k, (-12.0 * d).exp(), (-37.0 * d).exp());
        f_tot -= gk * (e1 - e2);
        k_tot += gk * (12.0 * e1 - 37.0 * e2);
        ConservativeEval {
            force_n: f_tot, tangent_stiff: k_tot.max(self.eps_convex),
            stored_energy: 0.0, jac_stiff: f_tot / stiff_scale.max(0.01),
        }
    }

    /// Evaluate dimensionless conservative normal wrench W_cons from indentation delta >= 0.
    pub fn evaluate(&self, delta: f64, integrity: f64, stiff_scale: f64) -> ConservativeEval {
        let d = delta.max(0.0);
        let eff_k = (self.k_hertz * stiff_scale.max(0.01) * integrity.clamp(1e-4, 1.0)).max(1e-6);
        if d <= 0.0 {
            return ConservativeEval { force_n: 0.0, tangent_stiff: self.eps_convex, stored_energy: 0.0, jac_stiff: 0.0 };
        }
        let d_half = d.sqrt();
        let (f_hertz, k_hertz_tan, u_hertz) = (eff_k * d * d_half, 1.5 * eff_k * d_half, 0.4 * eff_k * d * d * d_half);
        let c = self.c_smooth.max(1e-6);
        let (mut f_icnn, mut k_icnn, mut u_icnn) = (self.eps_convex * d, self.eps_convex, 0.5 * self.eps_convex * d * d);
        for i in 0..3 {
            let wi = self.w_icnn[i].max(0.0) * eff_k;
            let (u, u0) = (d - self.b_icnn[i], -self.b_icnn[i]);
            let phi0 = Self::icnn_phi(u0, c);
            f_icnn += wi * (Self::icnn_phi(u, c) - phi0);
            k_icnn += wi * (1.0 + u / (u * u + c * c).sqrt());
            u_icnn += wi * (Self::icnn_antideriv(u, c) - Self::icnn_antideriv(u0, c) - phi0 * d);
        }
        let (l1, l2, gk) = (12.0_f64, 37.0_f64, self.eff_jkr(c) * eff_k);
        let (e1, e2) = ((-l1 * d).exp(), (-l2 * d).exp());
        let (f_jkr, k_jkr, u_jkr) = (-gk * (e1 - e2), gk * (l1 * e1 - l2 * e2), gk * ((e1 - 1.0) / l1 - (e2 - 1.0) / l2));
        let (total_f, total_u) = (f_hertz + f_icnn + f_jkr, u_hertz + u_icnn + u_jkr);
        ConservativeEval {
            force_n: total_f, tangent_stiff: (k_hertz_tan + k_icnn + k_jkr).max(self.eps_convex),
            stored_energy: total_u, jac_stiff: total_f / stiff_scale.max(0.01),
        }
    }
}
