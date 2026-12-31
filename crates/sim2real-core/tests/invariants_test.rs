//! Falsifiable invariant & contract tests for sim2real-core (M1-M8).

use core::mem::size_of;
use sim2real_core::conservative::ConservativeModel;
use sim2real_core::even_pga::EvenPga;
use sim2real_core::homotopy_m8::{landau_cubic_root, split_radius_moreau_yosida};
use sim2real_core::oustaloup_wlf::OustaloupWlf;
use sim2real_core::rsf_friction::RsfModel;
use sim2real_core::tactile_m1::TactileOperatorM1;
use sim2real_core::topology_m7::{caratheodory_reduce_6d, hodge_h1_squeeze_energy, topology_merge};
use sim2real_core::{
    run_fisher_and_energy_audit, ContactState, ControlStepInput, CoreConfig, CoreController, TactileSample,
};

#[test]
fn contact_state_exact_31_f64_scalars() {
    assert_eq!(size_of::<ContactState>(), 31 * 8);
    assert_eq!(size_of::<ContactState>(), 248);
}

#[test]
fn m5_honest_3d_fisher_simpson_energy_and_live_passivity() {
    let rep = run_fisher_and_energy_audit();
    assert!(rep.rho_leak < 1e-6, "Fisher leak violated: {}", rep.rho_leak);
    assert!(rep.diag_norms.iter().all(|&d| d > 1e-9), "Rank collapse: {:?}", rep.diag_norms);
    assert!(rep.energy_balance_err <= 1e-10, "Simpson energy mismatch: {}", rep.energy_balance_err);
    assert_eq!(rep.passivity_violation, 0.0);
}

#[test]
fn m1_exact_full_gl3_crosstalk_and_gain_invariance() {
    let mut op_a = TactileOperatorM1::new();
    let mut op_b = TactileOperatorM1::new();
    // Non-diagonal invertible GL(3) cross-talk matrix B!
    let b = [[2.4, 0.35, -0.22], [-0.41, 0.65, 0.28], [0.19, -0.33, 3.10]];
    for k in 1..20 {
        let kf = k as f64;
        let v = [1.0 + 0.1 * kf + 0.03 * (kf * 0.7).sin(), 0.4 * (kf * 0.5).cos(), 0.3 * (kf * 0.9).sin()];
        let bv = [
            b[0][0] * v[0] + b[0][1] * v[1] + b[0][2] * v[2],
            b[1][0] * v[0] + b[1][1] * v[1] + b[1][2] * v[2],
            b[2][0] * v[0] + b[2][1] * v[1] + b[2][2] * v[2],
        ];
        let sa = TactileSample { c_norm: v[0], c_shear: [v[1], v[2]], edge_ratio: 0.2, hf_energy: 0.2, lf_energy: 1.0 };
        let sb = TactileSample { c_norm: bv[0], c_shear: [bv[1], bv[2]], edge_ratio: 0.2, hf_energy: 0.2, lf_energy: 1.0 };
        let oa = op_a.update(&sa, 0.01 + 0.002 * kf, 0.002);
        let ob = op_b.update(&sb, 0.01 + 0.002 * kf, 0.002);
        if k >= 5 {
            assert!((oa.gram_gl3_ratio - ob.gram_gl3_ratio).abs() < 1e-6, "GL(3) failed: {} vs {}", oa.gram_gl3_ratio, ob.gram_gl3_ratio);
        }
    }
}

#[test]
fn m2_polyconvex_and_m4_isotropic_zero_dc_tustin() {
    let cons = ConservativeModel::nominal();
    let mut prev_f = -1e-9;
    for k in 1..50 {
        let ev = cons.evaluate(0.002 * (k as f64), 1.0, 1.0);
        assert!(ev.force_n >= prev_f && ev.tangent_stiff > 0.0);
        prev_f = ev.force_n;
    }
    let mut ox = OustaloupWlf::nominal(0.35);
    let mut oy = OustaloupWlf::nominal(0.35);
    let (mut onx, mut otx, mut ony, mut oty) = ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]);
    let ex = ox.step(&mut onx, &mut otx, 0.2, [0.5, 0.0], 40.0, 1.0, 0.01);
    let ey = oy.step(&mut ony, &mut oty, 0.2, [0.0, 0.5], 40.0, 1.0, 0.01);
    assert!((ex.mem_t[0] - ey.mem_t[1]).abs() < 1e-12, "Oustaloup 2D not isotropic!");
    for _ in 0..800 { let _ = ox.step(&mut onx, &mut otx, 1.0, [1.0, 0.0], 85.0, 1.0, 0.01); }
    let steady = ox.step(&mut onx, &mut otx, 1.0, [1.0, 0.0], 85.0, 1.0, 0.01);
    assert!(steady.mem_n.abs() < 1e-3 && steady.mem_t[0].abs() < 1e-3);
    let rsf = RsfModel::nominal().evaluate(1.0, [0.05, -0.02], 5.0, 0.55, 0.008);
    assert!(rsf.diss_power >= 0.0);
}

#[test]
fn m7_death_zero_ghost_6d_caratheodory_hodge_and_multi_contact() {
    let mut ctrl = CoreController::new(CoreConfig::nominal());
    let out_dead = ctrl.step(&ControlStepInput { dt: 0.001, indent_n: 0.0, contact_active: 0, target_force_n: 1.0, ..Default::default() });
    assert_eq!(out_dead.cmd_force_n, 0.0);
    assert_eq!(out_dead.cmd_force_t, [0.0, 0.0]);
    assert_eq!(out_dead.wrench.res_perp, [0.0; 4]);

    let mut wrenches = [[0.0_f64; 6]; 12];
    let mut weights = [0.0_f64; 12];
    for i in 0..12 {
        let th = (i as f64) * 0.5235987756;
        wrenches[i] = [th.cos(), th.sin(), 1.0, 0.2 * th.sin(), -0.2 * th.cos(), 0.05 * (i as f64 - 5.5)];
        weights[i] = 1.0 + 0.1 * (i as f64);
    }
    let (w_red, cnt) = caratheodory_reduce_6d(&wrenches, &weights);
    assert!(cnt <= 7, "Caratheodory failed bound: {cnt}");
    for row in 0..6 {
        let s_in: f64 = (0..12).map(|i| weights[i] * wrenches[i][row]).sum();
        let s_out: f64 = (0..12).map(|i| w_red[i] * wrenches[i][row]).sum();
        assert!((s_in - s_out).abs() < 1e-10, "6D wrench row {row} drifted: {s_in} vs {s_out}");
    }
    // Live zero-heap multi-contact runtime test (9 inputs -> Caratheodory <= 7, Hodge H^1, merge!).
    let mut mc_in = [ControlStepInput {
        dt: 0.001, target_pos_t: [0.003, 0.001], indent_n: 0.00012, target_force_n: 0.75,
        meas_force_n: 0.72, contact_active: 1, temperature_c: 25.0,
        tactile: TactileSample { c_norm: 0.72, c_shear: [0.1, 0.0], edge_ratio: 0.1, hf_energy: 0.05, lf_energy: 1.0 },
        ..Default::default()
    }; 9];
    for (i, slot) in mc_in.iter_mut().enumerate() {
        let th = (i as f64) * 0.7;
        slot.pos_t = [0.002 * th.cos(), 0.002 * th.sin()];
    }
    mc_in[8].contact_active = 0;
    mc_in[8].indent_n = 0.0;
    let mc = ctrl.step_multi_contact(&mc_in, 9);
    assert!(mc.active_reduced_count <= 7 && mc.active_reduced_count >= 1);
    assert!(mc.hodge_squeeze_energy > 0.0 && mc.decompressed);
    assert_eq!(mc.passivity_violation, 0.0);
    assert!(hodge_h1_squeeze_energy([1.0, -1.0], [10.0, 10.0]) > 0.0);
    let a = ContactState::new_at_rest(0.5, 100.0, 0.5, 2.0);
    let b = ContactState::new_at_rest(0.5, 100.0, 0.5, 8.0);
    assert!((topology_merge(&a, &b, 1.0, 1.0, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]).theta_age - 4.0).abs() < 1e-12);
}

#[test]
fn m8_landau_bistable_hysteresis_and_my_adjoint() {
    let y_hi = landau_cubic_root(0.0, 0.0, 1.0, 1.0);
    let y_lo = landau_cubic_root(0.0, 0.0, 1.0, -1.0);
    assert!((y_hi - 1.0).abs() < 1e-8 && (y_lo + 1.0).abs() < 1e-8, "Landau not bistable at s=0!");
    let my = split_radius_moreau_yosida([5.0, 3.0], 1.0, 0.05);
    assert!((my.fwd_proj[0].hypot(my.fwd_proj[1]) - 1.0).abs() < 1e-12);
    assert!(my.bwd_jac_diag[0] <= 1.0 && my.bwd_jac_diag[1] <= 1.0 && my.richardson_grad_norm <= 1.0 + 1e-12);
    let rot = EvenPga::parallel_transport_rotor([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]).rotate_vec([0.0, 0.0, 1.0]);
    assert!((rot[1] - 1.0).abs() < 1e-12);
}

#[test]
fn core_1khz_latency_10_contacts_under_100us() {
    let mut ctrls: [CoreController; 10] = core::array::from_fn(|_| CoreController::new(CoreConfig::nominal()));
    let inp = ControlStepInput {
        dt: 0.001, target_pos_t: [0.003, 0.001], indent_n: 0.0001, target_force_n: 0.75,
        meas_force_n: 0.70, contact_active: 1,
        tactile: TactileSample { c_norm: 0.70, c_shear: [0.1, 0.0], edge_ratio: 0.1, hf_energy: 0.05, lf_energy: 1.0 },
        ..Default::default()
    };
    let t0 = std::time::Instant::now();
    for _ in 0..400 {
        for c in &mut ctrls { let o = c.step(&inp); assert!(o.cmd_force_n.is_finite()); }
    }
    let us_per_10_contacts = (t0.elapsed().as_secs_f64() * 1.0e6) / 400.0;
    assert!(us_per_10_contacts < 100.0, "10-contact step exceeded 100 us: {us_per_10_contacts:.2} us");
}
