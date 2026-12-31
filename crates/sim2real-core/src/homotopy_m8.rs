//! M8 Homotopy Bridge: Differentiable Training (s > 0) <-> Hard Passivity (s = 0).
//! True Landau bifurcation potential V_s(y; u) = y^4/4 + (2s-1)*a*y^2/2 - u*y
//! with exact bistable cubic equilibrium solver + Split-Radius Moreau-Yosida (||J_MY||_2 <= 1).

/// Single dimensionless homotopy parameter s in [0, 1] maps to arcsinh-RSF v_reg(s).
/// At s = 0, recovers exact v_thermal (zero 4x bias!).
#[inline]
pub fn homotopy_v_reg(s: f64, v_thermal: f64) -> f64 {
    let sc = s.clamp(0.0, 1.0);
    v_thermal.max(1e-5) * (1.0 + 40.0 * sc * sc)
}

/// Solve equilibrium dV_s/dy = y^3 + c * y - u = 0 for Landau potential V_s(y; u),
/// where c = (2s - 1) * alpha_welford.
/// - For s >= 0.5 (c >= 0): unique smooth monotone root (ImmuneRegimeGate).
/// - For s < 0.5 (c < 0): true bistable double-well cubic root selected via prev_y hysteresis (Schmitt Gate)!
pub fn landau_cubic_root(u: f64, s_homotopy: f64, alpha_welford: f64, prev_y: f64) -> f64 {
    let s = s_homotopy.clamp(0.0, 1.0);
    let c = (2.0 * s - 1.0) * alpha_welford.max(0.1);
    // Start Halley/Newton refinement from previous branch in bistable regime (preserves hysteresis!).
    let mut y = if c < 0.0 {
        let spinodal_u = (2.0 / 3.0) * (-c / 3.0).sqrt() * (-c);
        if u > spinodal_u {
            (u.abs().cbrt() + (-c).sqrt()).max(0.5)
        } else if u < -spinodal_u {
            -(u.abs().cbrt() + (-c).sqrt()).max(0.5)
        } else if prev_y >= 0.0 {
            (-c).sqrt().max(prev_y)
        } else {
            -(-c).sqrt().max(-prev_y)
        }
    } else {
        u / (1.0 + c + u * u).cbrt()
    };
    for _ in 0..6 {
        let f = y * y * y + c * y - u;
        let df = (3.0 * y * y + c).max(0.05);
        let d2f = 6.0 * y;
        let denom = (2.0 * df * df - f * d2f).max(1e-6);
        let step = (2.0 * f * df / denom).clamp(-1.5, 1.5);
        y -= step;
        if step.abs() < 1e-15 { break; }
    }
    y
}

/// Map Landau equilibrium branch y* into smooth gate openness alpha in [0, 1].
pub fn landau_gate_hysteretic(u_norm: f64, s_homotopy: f64, prev_y: &mut f64) -> f64 {
    let s = s_homotopy.clamp(0.0, 1.0);
    let y_star = landau_cubic_root(u_norm.abs() - 0.65, s, 1.0, *prev_y);
    *prev_y = y_star;
    let x = ((y_star + 1.0) * 0.5).clamp(0.0, 1.0);
    // C^2 quintic mapping guarantees zero derivative at endpoints 0 and 1.
    x * x * x * (x * (6.0 * x - 15.0) + 10.0)
}

/// Split-Radius Moreau-Yosida Bridge output:
/// - Forward pass: EXACT hard cone projection (eps_fwd = 0, zero soft-stick creep!).
/// - Backward adjoint: Moreau-Yosida resolvent with guaranteed ||J_MY||_2 <= 1!
#[derive(Debug, Clone, Copy, Default)]
pub struct SplitMoreauYosida {
    pub fwd_proj: [f64; 2],
    pub bwd_jac_diag: [f64; 2],
    pub richardson_grad_norm: f64,
}

pub fn split_radius_moreau_yosida(f_trial: [f64; 2], radius: f64, eps_bwd: f64) -> SplitMoreauYosida {
    let r = radius.max(0.0);
    let mag = f_trial[0].hypot(f_trial[1]);
    let fwd_proj = if r <= 0.0 {
        [0.0, 0.0]
    } else if mag <= r || mag <= 1e-12 {
        f_trial
    } else {
        let sc = r / mag;
        [f_trial[0] * sc, f_trial[1] * sc]
    };
    let jac_at = |e: f64| -> [f64; 2] {
        let denom = (mag * mag + e * e).sqrt().max(1e-12);
        let j_rad = if mag <= r { 1.0 } else { (e * e) / (denom * denom) };
        let j_tan = (r / denom).min(1.0);
        [j_rad.clamp(0.0, 1.0), j_tan.clamp(0.0, 1.0)]
    };
    let e1 = eps_bwd.max(1e-4);
    let (j1, j2) = (jac_at(e1), jac_at(0.5 * e1));
    let bwd_jac_diag = [
        ((4.0 * j2[0] - j1[0]) / 3.0).clamp(0.0, 1.0),
        ((4.0 * j2[1] - j1[1]) / 3.0).clamp(0.0, 1.0),
    ];
    SplitMoreauYosida { fwd_proj, bwd_jac_diag, richardson_grad_norm: bwd_jac_diag[0].max(bwd_jac_diag[1]) }
}

/// Homotopy Trust-Region Gate rho_hom: rejects soft-stick creep exploitation during continuation.
pub fn homotopy_trust_region_accept(creep_vel_nd: f64, sensor_noise_floor_nd: f64) -> bool {
    creep_vel_nd.abs() <= sensor_noise_floor_nd.max(1e-4)
}
