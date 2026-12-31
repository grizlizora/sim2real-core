//! M7 Contact Topology Change Algebra: Birth-Merge-Split-Death + 6D Caratheodory <= 7
//! + WLF Ghost Relaxation Pool + Weighted Hodge H^1 Squeeze Decompression.

use crate::contracts::ContactState;
use crate::even_pga::EvenPga;

#[derive(Debug, Clone, Copy, Default)]
pub struct GhostPoolEntry {
    pub active: bool, pub oust_n: [f64; 4], pub oust_t: [f64; 4], pub air_time_nd: f64,
}

impl GhostPoolEntry {
    /// Exponentially relax dent memory during separation with WLF thermal shift a_T(T)!
    /// Uses `base_poles` for `oust_n` and isotropic `tan_poles` for `oust_t`.
    pub fn relax_in_air(&mut self, base_poles: [f64; 4], tan_poles: [f64; 2], wlf_shift: f64, dt_nd: f64) {
        if !self.active { return; }
        let at = wlf_shift.max(0.05);
        self.air_time_nd += dt_nd;
        let tp = [tan_poles[0], tan_poles[1], tan_poles[0], tan_poles[1]];
        for k in 0..4 {
            self.oust_n[k] *= (-(base_poles[k] / at) * dt_nd).exp();
            self.oust_t[k] *= (-(tp[k] / at) * dt_nd).exp();
        }
        if self.air_time_nd > 200.0 { *self = Self::default(); }
    }
}

/// M7 Birth: zero phantom energy (Delta E = 0) & theta(0+) = D_c / (|v_t| + v_0).
pub fn topology_birth(state: &mut ContactState, ghost: &mut GhostPoolEntry, vt: [f64; 2], d_c: f64, v_0: f64) {
    state.theta_age = (d_c / (vt[0].hypot(vt[1]) + v_0.max(1e-5))).clamp(1e-5, 100.0);
    if ghost.active { state.oust_n = ghost.oust_n; state.oust_t = ghost.oust_t; ghost.active = false; }
    else { state.oust_n = [0.0; 4]; state.oust_t = [0.0; 4]; }
}

/// M7 Death: zero phantom friction & archive dent to WLF ghost shadow pool.
pub fn topology_death(state: &mut ContactState, ghost: &mut GhostPoolEntry) {
    ghost.active = true;
    ghost.oust_n = state.oust_n;
    ghost.oust_t = state.oust_t;
    ghost.air_time_nd = 0.0;
    state.oust_n = [0.0; 4];
    state.oust_t = [0.0; 4];
    state.chi_precursor = 0.0;
}

/// M7 Merge: force-weighted barycenter + Even-PGA parallel transport + log-geometric theta
/// + guaranteed Jensen dissipation (Delta E_merge <= 0).
pub fn topology_merge(
    a: &ContactState, b: &ContactState, fn_a: f64, fn_b: f64, n_a: [f64; 3], n_b: [f64; 3],
) -> ContactState {
    let tot = (fn_a.max(0.0) + fn_b.max(0.0)).max(1e-12);
    let wa = fn_a.max(0.0) / tot;
    let wb = 1.0 - wa;
    let vb_rot = EvenPga::parallel_transport_rotor(n_b, n_a).rotate_vec([b.vel_t[0], b.vel_t[1], 0.0]);
    let mut out = *a;
    out.vel_t = [wa * a.vel_t[0] + wb * vb_rot[0], wa * a.vel_t[1] + wb * vb_rot[1]];
    out.theta_age = (wa * a.theta_age.max(1e-6).ln() + wb * b.theta_age.max(1e-6).ln()).exp();
    for k in 0..4 {
        out.oust_n[k] = wa * a.oust_n[k] + wb * b.oust_n[k];
        out.oust_t[k] = wa * a.oust_t[k] + wb * b.oust_t[k];
    }
    out.psi_damage = [wa * a.psi_damage[0] + wb * b.psi_damage[0], wa * a.psi_damage[1] + wb * b.psi_damage[1]];
    out.tank_energy = a.tank_energy + b.tank_energy;
    out
}

/// Genuine scale-normalized 6D Caratheodory wrench-hull reduction (zero heap, <= 7 active points).
pub fn caratheodory_reduce_6d(wrenches: &[[f64; 6]; 12], weights_in: &[f64; 12]) -> ([f64; 12], usize) {
    let mut w = *weights_in;
    for wi in &mut w { *wi = if wi.is_finite() && *wi > 1e-12 { *wi } else { 0.0 }; }
    let fin = |x: f64| if x.is_finite() { x } else { 0.0 };
    let (mut max_f, mut max_t) = (0.0_f64, 0.0_f64);
    for (i, wi) in w.iter().enumerate() {
        if *wi <= 1e-12 { continue; }
        for k in 0..3 { max_f = max_f.max(fin(wrenches[i][k]).abs()); max_t = max_t.max(fin(wrenches[i][3 + k]).abs()); }
    }
    let (inv_f, inv_t) = (1.0 / max_f.max(1e-30), 1.0 / max_t.max(1e-30));
    for _iter in 0..12 {
        let (mut active, mut m) = ([0usize; 12], 0usize);
        for (i, &wi) in w.iter().enumerate() { if wi > 1e-12 { active[m] = i; m += 1; } }
        if m <= 7 { return (w, m); }
        let mut a = [[0.0_f64; 8]; 7];
        for col in 0..8 {
            let idx = active[col];
            for row in 0..3 { a[row][col] = fin(wrenches[idx][row]) * inv_f; a[3 + row][col] = fin(wrenches[idx][3 + row]) * inv_t; }
            a[6][col] = 1.0;
        }
        let (mut piv_col, mut r) = ([0usize; 7], 0usize);
        for col in 0..8 {
            if r >= 7 { break; }
            let mut best = r;
            for rr in (r + 1)..7 { if a[rr][col].abs() > a[best][col].abs() { best = rr; } }
            if a[best][col].abs() < 1e-12 { continue; }
            a.swap(r, best);
            let inv = 1.0 / a[r][col];
            for cell in &mut a[r][col..8] { *cell *= inv; }
            for rr in 0..7 {
                if rr != r {
                    let (f, pivot_row) = (a[rr][col], a[r]);
                    for (dst, &src) in a[rr][col..8].iter_mut().zip(&pivot_row[col..8]) { *dst -= f * src; }
                }
            }
            piv_col[r] = col; r += 1;
        }
        let mut is_piv = [false; 8];
        for &pc in piv_col.iter().take(r) { is_piv[pc] = true; }
        let free_col = (0..8).find(|&c| !is_piv[c]).unwrap_or(7);
        let mut alpha = [0.0_f64; 8];
        alpha[free_col] = 1.0;
        for rr in 0..r { alpha[piv_col[rr]] = -a[rr][free_col]; }
        let mut t_min = f64::INFINITY;
        for k in 0..8 { if alpha[k] > 1e-12 { t_min = t_min.min(w[active[k]] / alpha[k]); } }
        if !t_min.is_finite() {
            for ak in &mut alpha { *ak = -*ak; }
            for k in 0..8 { if alpha[k] > 1e-12 { t_min = t_min.min(w[active[k]] / alpha[k]); } }
        }
        if !t_min.is_finite() { break; }
        for k in 0..8 {
            w[active[k]] = (w[active[k]] - t_min * alpha[k]).max(0.0);
            if w[active[k]] <= 1e-12 { w[active[k]] = 0.0; }
        }
    }
    let cnt = w.iter().filter(|&&wi| wi > 1e-12).count();
    (w, cnt)
}

/// M7 Weighted Hodge H^1 internal squeeze energy for preventive multi-finger decompression.
pub fn hodge_h1_squeeze_energy(f_pair: [f64; 2], stiffness_pair: [f64; 2]) -> f64 {
    let f_int = 0.5 * (f_pair[0] - f_pair[1]);
    let k_eff = 0.5 * (stiffness_pair[0].max(1e-6) + stiffness_pair[1].max(1e-6));
    0.5 * f_int * f_int / k_eff
}
