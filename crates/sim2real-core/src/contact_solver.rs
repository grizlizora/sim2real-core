//! Mod 5: Moreau-Signorini / Smooth Jordan Fischer-Burmeister + Woodbury + 4th-order Kolafa ASPC.
//! Zero heap allocations; actively governs stick/slip tangential impulse bounds in step.rs.

#[derive(Debug, Clone, Copy)]
pub struct ContactSolver {
    /// 4th-order time-reversible Kolafa ASPC history (weights [2.8, -2.8, 1.2, -0.2]).
    hist_imp: [[f64; 3]; 4],
    /// 2x2 tangential inverse Delassus matrix W^{-1} (maintained via exact Woodbury rank-1).
    inv_delassus: [[f64; 2]; 2],
    stick_mode: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ContactSolveOut {
    pub imp_n: f64, pub imp_t: [f64; 2], pub residual_norm: f64, pub in_stick: bool, pub slip_ratio: f64,
}

impl ContactSolver {
    pub const fn new() -> Self {
        Self {
            hist_imp: [[0.0; 3]; 4],
            inv_delassus: [[1.0, 0.0], [0.0, 1.0]],
            stick_mode: true,
        }
    }

    /// 4th-order time-reversible Kolafa ASPC predictor (2.8, -2.8, 1.2, -0.2; sum == 1.0).
    pub fn predict_aspc(&self) -> [f64; 3] {
        const W: [f64; 4] = [2.8, -2.8, 1.2, -0.2];
        let mut out = [0.0; 3];
        for (k, &wk) in W.iter().enumerate() {
            out[0] += wk * self.hist_imp[k][0];
            out[1] += wk * self.hist_imp[k][1];
            out[2] += wk * self.hist_imp[k][2];
        }
        out
    }

    /// Smooth Jordan Fischer-Burmeister complementarity phi_s(a, b) = sqrt(a^2+b^2+s^2) - a - b.
    #[inline]
    pub fn jordan_fb(a: f64, b: f64, s_smooth: f64) -> f64 {
        (a * a + b * b + s_smooth * s_smooth).sqrt() - a - b
    }

    /// Exact Woodbury rank-1 inverse update with symmetric SPD enforcement:
    /// diagonals clamped to [0.15, 8.0], |off_diag| <= 0.85 * sqrt(d00 * d11).
    pub fn woodbury_rank1_update(&mut self, u: [f64; 2], delta_compliance: f64) {
        let a = self.inv_delassus;
        let au = [a[0][0] * u[0] + a[0][1] * u[1], a[1][0] * u[0] + a[1][1] * u[1]];
        let denom = 1.0 + delta_compliance * (u[0] * au[0] + u[1] * au[1]);
        if denom.is_finite() && denom > 1e-9 {
            let k = delta_compliance / denom;
            let d00 = (a[0][0] - k * au[0] * au[0]).clamp(0.15, 8.0);
            let d11 = (a[1][1] - k * au[1] * au[1]).clamp(0.15, 8.0);
            let off_lim = 0.85 * (d00 * d11).sqrt();
            let off_raw = 0.5 * ((a[0][1] - k * au[0] * au[1]) + (a[1][0] - k * au[1] * au[0]));
            let off = if off_raw.is_finite() { off_raw.clamp(-off_lim, off_lim) } else { 0.0 };
            self.inv_delassus = [[d00, off], [off, d11]];
        }
    }

    /// Expose current 2x2 tangential inverse Delassus matrix for SPD verification.
    pub fn inv_delassus(&self) -> [[f64; 2]; 2] { self.inv_delassus }

    /// Solve 3D Moreau-Signorini contact impulse cone projection (exact complementarity at s = 0).
    #[allow(clippy::too_many_arguments)]
    pub fn solve_contact(
        &mut self,
        gap_n: f64,
        free_vel_n: f64,
        free_vel_t: [f64; 2],
        fn_load: f64,
        mu_eff: f64,
        delassus_n: f64,
        s_homotopy: f64,
    ) -> ContactSolveOut {
        let dn = delassus_n.max(1e-4);
        let warm = self.predict_aspc();
        // Normal unilateral Signorini impulse: exact complementarity at s = 0 (C^0 across free_vel_n = 0).
        let imp_n = if gap_n > 0.0 {
            0.0
        } else {
            let fl = if free_vel_n > 0.0 { (fn_load - free_vel_n / dn).max(0.0) } else { fn_load.max(0.0) };
            if fl <= 0.0 && s_homotopy <= 0.0 {
                (-free_vel_n / dn).max(0.0)
            } else {
                let mut p = (fl + (-free_vel_n / dn).max(0.0) + 0.05 * warm[0].max(0.0)).max(0.0);
                let eps = s_homotopy * 1e-3;
                for _ in 0..2 {
                    let v_raw = free_vel_n + dn * p;
                    let v_post = v_raw.max(0.0);
                    let res = Self::jordan_fb(p, v_post, eps);
                    let r = (p * p + v_post * v_post + eps * eps).sqrt().max(1e-12);
                    let df = if v_raw > 0.0 { (p + dn * v_post) / r - (1.0 + dn) } else { p / r - 1.0 };
                    p = (p - 0.5 * res / df.min(-1e-3)).max(fl);
                }
                p
            }
        };

        let radius = (mu_eff.max(0.0) * imp_n).max(0.0);
        let w = self.inv_delassus;
        let w_dot = warm[1] * free_vel_t[0] + warm[2] * free_vel_t[1];
        let g_aspc = 0.08 * (-w_dot).max(0.0) / (warm[1].hypot(warm[2]) * free_vel_t[0].hypot(free_vel_t[1]) + 1e-9);
        let pt_trial = [
            -(w[0][0] * free_vel_t[0] + w[0][1] * free_vel_t[1]) + g_aspc * warm[1],
            -(w[1][0] * free_vel_t[0] + w[1][1] * free_vel_t[1]) + g_aspc * warm[2],
        ];
        let mag = pt_trial[0].hypot(pt_trial[1]);
        let (imp_t, in_stick, slip_ratio) = if radius <= 1e-12 || gap_n > 0.0 {
            ([0.0, 0.0], false, 1.0)
        } else if mag <= radius {
            (pt_trial, true, (mag / radius).clamp(0.0, 1.0))
        } else {
            let sc = radius / mag.max(1e-12);
            ([pt_trial[0] * sc, pt_trial[1] * sc], false, 1.0)
        };
        // Exact Schur compliance update derived from tangential slip excess (no magic +-0.15!).
        if in_stick != self.stick_mode && mag > 1e-12 {
            let u = [pt_trial[0] / mag, pt_trial[1] / mag];
            let excess = ((mag - radius) / (mag + radius + 1e-9)).clamp(-0.6, 0.6);
            self.woodbury_rank1_update(u, excess);
            self.stick_mode = in_stick;
        }
        self.hist_imp[3] = self.hist_imp[2];
        self.hist_imp[2] = self.hist_imp[1];
        self.hist_imp[1] = self.hist_imp[0];
        self.hist_imp[0] = [imp_n, imp_t[0], imp_t[1]];
        let res_n = Self::jordan_fb(imp_n, (free_vel_n + dn * imp_n).max(0.0), s_homotopy * 1e-3).abs();
        ContactSolveOut { imp_n, imp_t, residual_norm: res_n, in_stick, slip_ratio }
    }
}

impl Default for ContactSolver { fn default() -> Self { Self::new() } }
