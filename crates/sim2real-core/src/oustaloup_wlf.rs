//! Mod 4: W_mem — Zero-DC Positive Exponential-Integrator FOH Oustaloup D_t^alpha + WLF shift.
//! Exact FOH semigroup r = exp(-wk*dt) in (0, 1) (monotone, non-oscillatory for ALL dt > 0 & T),
//! unclamped WLF pole ordering across [-40 K, +120 K], & analytical d/d(alpha) Jacobians.

#[derive(Debug, Clone, Copy)]
pub struct OustaloupWlf {
    pub alpha: f64,
    pub c1_wlf: f64,
    pub c2_wlf: f64,
    pub gain_n: f64,
    pub gain_t: f64,
    /// 4 normal poles spanning [0.015, 2.40] (dimensionless omega_{k,0} * T_ref).
    pub base_poles: [f64; 4],
    /// Isotropic 2-pole bank shared identically by tangential x and y axes!
    pub tan_poles: [f64; 2],
    prev_vel_n: f64,
    prev_vel_t: [f64; 2],
}

#[derive(Debug, Clone, Copy, Default)]
pub struct OustaloupEval {
    pub mem_n: f64,
    pub mem_t: [f64; 2],
    pub wlf_shift: f64,
    pub semenov_number: f64,
    pub jac_alpha_n: f64,
    pub jac_alpha_t: [f64; 2],
}

impl OustaloupWlf {
    pub const fn nominal(alpha: f64) -> Self {
        Self {
            alpha, c1_wlf: 8.86, c2_wlf: 101.6, gain_n: 0.08, gain_t: 0.14,
            base_poles: [0.015, 0.085, 0.45, 2.40],
            tan_poles: [0.06, 0.85],
            prev_vel_n: 0.0,
            prev_vel_t: [0.0, 0.0],
        }
    }

    /// WLF time-temperature superposition factor a_T(Delta T) > 0.
    pub fn wlf_shift_factor(&self, delta_temp_k: f64) -> f64 {
        if delta_temp_k.abs() < 1e-12 { return 1.0; }
        let dt = delta_temp_k.clamp(-40.0, 120.0);
        let denom = (self.c2_wlf + dt).max(15.0);
        10.0_f64.powf((-self.c1_wlf * dt / denom).clamp(-2.5, 2.5))
    }

    /// Exact FOH exponential-integrator washout: y[n] = r*y[n-1] + (1-phi1)*u[n] + (phi1-r)*u[n-1];
    /// returns h[n] = u[n] - y[n] (strictly H(0) = 0, r = exp(-wk*dt) in (0, 1), monotone!).
    #[inline]
    pub(crate) fn exp_washout(state: &mut f64, u_now: f64, u_prev: f64, wk: f64, dt_nd: f64) -> f64 {
        let z = (wk * dt_nd.max(1e-6)).max(1e-12);
        let r = (-z).exp();
        let phi1 = if z < 1e-4 { 1.0 - 0.5 * z + z * z / 6.0 - z * z * z / 24.0 } else { -(-z).exp_m1() / z };
        let (b_now, b_prev) = ((1.0 - phi1).max(0.0), (phi1 - r).max(0.0));
        *state = (r * *state + b_now * u_now + b_prev * u_prev).clamp(-50.0, 50.0);
        u_now - *state
    }

    /// Advance 4-pole normal + isotropic 2x2 tangential Zero-DC FOH exponential Oustaloup cascade.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self, oust_n: &mut [f64; 4], oust_t: &mut [f64; 4], vel_n: f64, vel_t: [f64; 2],
        delta_temp_k: f64, dt_nd: f64, diss_power_nd: f64,
    ) -> OustaloupEval {
        let a_t = self.wlf_shift_factor(delta_temp_k);
        self.step_with_wlf(oust_n, oust_t, vel_n, vel_t, delta_temp_k, a_t, dt_nd, diss_power_nd)
    }

    /// Hoisted-WLF entry point avoiding redundant 10^x evaluation across multi-contact batches.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_wlf(
        &mut self, oust_n: &mut [f64; 4], oust_t: &mut [f64; 4], vel_n: f64, vel_t: [f64; 2],
        delta_temp_k: f64, a_t: f64, dt_nd: f64, diss_power_nd: f64,
    ) -> OustaloupEval {
        let alpha_c = self.alpha.clamp(0.05, 0.95);
        let a_t_s = if a_t.is_finite() { a_t.clamp(1e-4, 1e4) } else { 1.0 };
        let (mut sum_n, mut dsum_dalpha) = (0.0, 0.0);
        for (k, &p0) in self.base_poles.iter().enumerate() {
            let wk = p0 / a_t_s;
            let hp = Self::exp_washout(&mut oust_n[k], vel_n, self.prev_vel_n, wk, dt_nd);
            let w = wk.powf(alpha_c - 0.5) * 0.25;
            sum_n += w * hp;
            dsum_dalpha += w * (1.0 + alpha_c * wk.ln()) * hp;
        }
        // WLF tangential normalization a_T.min(1.0)^(1 - alpha) preserving Zero-DC & exact d/d(alpha)!
        let a_clamp = a_t_s.min(1.0);
        let (t_norm, ln_a) = (a_clamp.powf(1.0 - alpha_c), a_clamp.ln());
        let (mut sum_t, mut dsum_t) = ([0.0_f64; 2], [0.0_f64; 2]);
        for (p_idx, &p0) in self.tan_poles.iter().enumerate() {
            let wk = p0 / a_t_s;
            let w = wk.powf(alpha_c - 0.5) * 0.5;
            let w_jac = t_norm * w * (1.0 + alpha_c * (wk.ln() - ln_a));
            for ax in 0..2 {
                let hp = Self::exp_washout(&mut oust_t[ax * 2 + p_idx], vel_t[ax], self.prev_vel_t[ax], wk, dt_nd);
                sum_t[ax] += w * hp;
                dsum_t[ax] += w_jac * hp;
            }
        }
        (self.prev_vel_n, self.prev_vel_t) = (vel_n, vel_t);

        let mem_n = self.gain_n * alpha_c * sum_n;
        let mem_t = [self.gain_t * alpha_c * t_norm * sum_t[0], self.gain_t * alpha_c * t_norm * sum_t[1]];
        let se_cont = (diss_power_nd * (self.c1_wlf / self.c2_wlf) * 8.0 / (1.0 + 0.04 * delta_temp_k.abs()))
            .clamp(0.0, 5.0);
        OustaloupEval {
            mem_n, mem_t, wlf_shift: a_t_s, semenov_number: se_cont,
            jac_alpha_n: self.gain_n * dsum_dalpha,
            jac_alpha_t: [self.gain_t * dsum_t[0], self.gain_t * dsum_t[1]],
        }
    }
}
