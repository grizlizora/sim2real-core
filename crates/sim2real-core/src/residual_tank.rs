//! Mod 7: W_res = P_perp^phys r_psi + Scale-Invariant Landau Gate + Full-Axis Energy Tank (R1-R4).
use crate::homotopy_m8::{landau_gate_hysteretic, split_radius_moreau_yosida};
use crate::step_io::{ema_alpha_dt, zoh_decay};

#[derive(Debug, Clone, Copy)]
pub struct ResidualTank {
    w_res: [f64; 4], welford_n: f64, welford_mean: f64, welford_m2: f64, landau_y: f64, prev_kp_nd: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ResidualTankOut {
    pub res_perp: [f64; 4], pub certified_cmd_t: [f64; 2], pub certified_fn: f64,
    pub passivity_violation: f64, pub gate_alpha: f64, pub tank_scale: f64,
}

impl ResidualTank {
    pub const fn new() -> Self {
        Self { w_res: [0.0; 4], welford_n: 0.0, welford_mean: 0.0, welford_m2: 1e-4, landau_y: -1.0, prev_kp_nd: 0.055 }
    }

    /// Modified Gram-Schmidt G_M-orthogonal projector P_perp^phys with relative collinearity threshold.
    pub fn project_orthogonal_nullspace(r: [f64; 4], basis: &[[f64; 4]; 3]) -> [f64; 4] {
        let (mut q, mut valid) = ([[0.0; 4]; 3], [false; 3]);
        for i in 0..3 {
            let b_norm = dot4(basis[i], basis[i]).sqrt();
            let mut v = basis[i];
            for j in 0..i {
                if valid[j] {
                    let d = dot4(v, q[j]);
                    for k in 0..4 { v[k] -= d * q[j][k]; }
                }
            }
            let n = dot4(v, v).sqrt();
            if n > 1e-6 * b_norm.max(1e-6) {
                for k in 0..4 { q[i][k] = v[k] / n; }
                valid[i] = true;
            }
        }
        let mut out = r;
        for i in 0..3 {
            if valid[i] { let d = dot4(out, q[i]); for k in 0..4 { out[k] -= d * q[i][k]; } }
        }
        out
    }

    /// Compute orthogonal residual W_res and enforce Port-Hamiltonian Energy Tank (R1-R4).
    #[allow(clippy::too_many_arguments)]
    pub fn step_total_command(
        &mut self, tank_energy_nd: &mut f64, tank_min: f64, tank_max: f64,
        err_p: [f64; 2], err_v: [f64; 2], vt: [f64; 2],
        u_passive_damp: [f64; 2], u_active_base: [f64; 2],
        cmd_fn_raw: f64, vel_n: f64, kp_nd: f64, bw_scale: f64, ft_cap: f64,
        phys_basis: &[[f64; 4]; 3], s_hom: f64, abf_index: f64, dt_nd: f64,
        enable_tank: bool, enable_landau: bool, retreat: bool,
    ) -> ResidualTankOut {
        let innov = err_p[0].hypot(err_p[1]) + 0.35 * err_v[0].hypot(err_v[1]);
        self.welford_n = (self.welford_n + dt_nd).min(200.0);
        let a_w = ema_alpha_dt(1.0 / self.welford_n.max(1.0), dt_nd);
        let d = innov - self.welford_mean;
        self.welford_mean += a_w * d;
        if self.welford_n >= 200.0 {
            let (m_dec, _) = zoh_decay(199.0 / 200.0, dt_nd);
            self.welford_m2 *= m_dec;
        }
        self.welford_m2 += d * (innov - self.welford_mean) * dt_nd;
        let std = (self.welford_m2 / self.welford_n.max(2.0)).sqrt().max(0.02);
        let u_norm = ((innov - self.welford_mean) / std).clamp(0.0, 4.0);
        let u_drive = u_norm.max(1.10 * abf_index) * (0.40 + 0.60 * bw_scale.clamp(0.0, 1.0));
        let gate_alpha = if retreat || !enable_landau { 0.0 }
            else { landau_gate_hysteretic(u_drive, s_hom, &mut self.landau_y) };

        let vt_n = vt[0].hypot(vt[1]);
        let sig_perp = ((err_p[0] + 0.35 * err_v[0]) * vt[1] - (err_p[1] + 0.35 * err_v[1]) * vt[0]) / (vt_n + 0.05);
        let u_gmax = (0.18 * ft_cap).min(0.014) * bw_scale * bw_scale;
        let r_raw = [
            0.0,
            (self.w_res[1] + 0.012 * bw_scale * err_v[0]).clamp(-0.06, 0.06),
            (self.w_res[2] + 0.012 * bw_scale * err_v[1]).clamp(-0.06, 0.06),
            u_gmax * (((self.w_res[3] + 0.025) * sig_perp) / (u_gmax + 1e-6)).tanh(),
        ];
        let res_perp = Self::project_orthogonal_nullspace(r_raw, phys_basis);
        let g = gate_alpha * res_perp[3] / (vt_n + 1e-3);
        let u_gyro = [g * vt[1], -g * vt[0]];
        let u_act = [u_active_base[0] + gate_alpha * res_perp[1] + u_gyro[0], u_active_base[1] + gate_alpha * res_perp[2] + u_gyro[1]];

        // Consistent Euclidean L2 cone in BOTH branches (eliminates box_cap ablation artifact!).
        let u_pass_lim = split_radius_moreau_yosida(u_passive_damp, ft_cap, 0.01).fwd_proj;
        let (p_pass_raw, vt_sq) = (u_pass_lim[0] * vt[0] + u_pass_lim[1] * vt[1], vt[0] * vt[0] + vt[1] * vt[1]);
        let (u_pass_cert, p_pass_leak) = if enable_tank && p_pass_raw > 0.0 {
            if vt_sq > 1e-14 { let s = p_pass_raw / vt_sq; ([u_pass_lim[0] - s * vt[0], u_pass_lim[1] - s * vt[1]], 0.0) }
            else { ([0.0, 0.0], 0.0) }
        } else { (u_pass_lim, p_pass_raw.max(0.0)) };
        let p_r1 = (-(u_pass_cert[0] * vt[0] + u_pass_cert[1] * vt[1])).max(0.0);
        let u_act_dot_v = u_act[0] * vt[0] + u_act[1] * vt[1];
        let p_r4 = 0.5 * (kp_nd - self.prev_kp_nd).max(0.0) * (err_p[0] * err_p[0] + err_p[1] * err_p[1]) / dt_nd.max(1e-6);
        self.prev_kp_nd = kp_nd;

        let (p_norm_act, p_norm_abs) = ((cmd_fn_raw * vel_n).max(0.0), (-cmd_fn_raw * vel_n).max(0.0) * 0.85);
        let base_avail = (*tank_energy_nd - tank_min).max(0.0) + (p_r1 + p_norm_abs) * dt_nd;
        let net_need = (u_act_dot_v.max(0.0) + p_norm_act + p_r4) * dt_nd;
        let tank_scale = if enable_tank && net_need + p_pass_leak * dt_nd > base_avail && net_need > 1e-16 {
            (((base_avail - p_pass_leak * dt_nd).max(0.0) / net_need).clamp(0.0, 1.0) * (1.0 - 1e-12)).max(0.0)
        } else { 1.0 };

        let raw_t = [u_pass_cert[0] + tank_scale * u_act[0], u_pass_cert[1] + tank_scale * u_act[1]];
        let mut certified_cmd_t = split_radius_moreau_yosida(raw_t, ft_cap, 0.01).fwd_proj;
        let mut certified_fn = if cmd_fn_raw * vel_n > 0.0 { tank_scale * cmd_fn_raw } else { cmd_fn_raw };
        let u_act_real = [certified_cmd_t[0] - u_pass_cert[0], certified_cmd_t[1] - u_pass_cert[1]];
        let p_act_real = u_act_real[0] * vt[0] + u_act_real[1] * vt[1];
        let (p_act_pos, p_r2) = (p_act_real.max(0.0), (-p_act_real).max(0.0) * 0.50);
        let p_norm_real = if cmd_fn_raw * vel_n > 0.0 { (certified_fn * vel_n).max(0.0) } else { 0.0 };
        let avail_e = base_avail + p_r2 * dt_nd;
        let (post_need, post_b) = ((p_act_pos + p_norm_real) * dt_nd, (avail_e - (tank_scale * p_r4 + p_pass_leak) * dt_nd).max(0.0));
        let beta = if enable_tank && post_need > post_b && post_need > 1e-16 {
            ((post_b / post_need).clamp(0.0, 1.0) * (1.0 - 1e-12)).max(0.0)
        } else { 1.0 };
        if beta < 1.0 {
            certified_cmd_t = [u_pass_cert[0] + beta * u_act_real[0], u_pass_cert[1] + beta * u_act_real[1]];
            if cmd_fn_raw * vel_n > 0.0 { certified_fn *= beta; }
        }
        let realized_inj = (beta * (p_act_pos + p_norm_real) + tank_scale * p_r4 + p_pass_leak) * dt_nd;
        let passivity_violation = (realized_inj - avail_e - 1e-14).max(0.0);
        let net_de = (p_r1 + p_norm_abs + p_r2) * dt_nd - realized_inj;
        *tank_energy_nd = if enable_tank { (*tank_energy_nd + net_de).clamp(tank_min, tank_max) } else { (*tank_energy_nd + net_de).max(0.0) };
        let ((w_dec, w_dt), (w3_dec, w3_dt)) = (zoh_decay(0.992, dt_nd), zoh_decay(0.995, dt_nd));
        let w_drv = Self::project_orthogonal_nullspace([0.0, err_p[0], err_p[1], 0.0], phys_basis);
        for (slot, &drv) in self.w_res[1..3].iter_mut().zip(&w_drv[1..3]) { *slot = (w_dec * *slot + 0.025 * drv * gate_alpha * w_dt).clamp(-0.06, 0.06); }
        self.w_res[3] = (w3_dec * self.w_res[3] + 0.004 * gate_alpha * sig_perp.abs().min(1.0) * w3_dt).clamp(-0.03, 0.03);
        ResidualTankOut { res_perp, certified_cmd_t, certified_fn, passivity_violation, gate_alpha, tank_scale }
    }
}

impl Default for ResidualTank { fn default() -> Self { Self::new() } }
#[inline]
fn dot4(a: [f64; 4], b: [f64; 4]) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] }
