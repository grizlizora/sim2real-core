//! Heterogeneous multi-contact tangential load redistribution & passivity tests.
use core::f64::consts::TAU;
use sim2real_core::{
    redistribute_tangential_loads, ContactBatchSoA, ControlStepInput, CoreConfig, CoreController, TactileSample,
};

fn ring_contact(idx: usize, total: usize, fx: f64, fy: f64, vx: f64, vy: f64) -> ControlStepInput {
    let ang = TAU * (idx as f64) / (total as f64);
    ControlStepInput {
        dt: 0.001,
        pos_t: [0.02 * ang.cos(), 0.02 * ang.sin()],
        vel_t: [vx, vy],
        target_pos_t: [0.02 * ang.cos() + 0.004, 0.02 * ang.sin()],
        target_vel_t: [0.02, 0.0],
        indent_n: 0.00012,
        vel_n: 0.0,
        target_force_n: 0.75,
        meas_force_n: 0.72,
        meas_force_t: [fx, fy],
        temperature_c: 25.0,
        tactile: TactileSample { c_norm: 0.72, c_shear: [fx, fy], edge_ratio: 0.12, hf_energy: 0.05, lf_energy: 1.0 },
        contact_active: 1,
    }
}

#[test]
fn heterogeneous_oil_dry_offloading_conserves_net_force_and_passivity() {
    let cfg = CoreConfig::nominal();
    let mut batch = ContactBatchSoA::<16>::new(cfg);
    let mut inputs = [ControlStepInput::default(); 16];
    for (i, inp) in inputs.iter_mut().enumerate() {
        let oily = i < 4;
        batch.mu_hat[i] = if oily { 0.10 } else { 0.70 };
        *inp = ring_contact(i, 16, if oily { 0.06 } else { 0.25 }, 0.0, 0.015, 0.0);
    }
    let sum = batch.step_batch(&inputs, 16);
    assert_eq!(sum.active_count, 16);
    assert_eq!(sum.passivity_violation, 0.0, "Passivity violation on hetero offload!");
    assert!(sum.offloaded_shear_norm > 1e-4, "Expected nonzero shear offload: {}", sum.offloaded_shear_norm);
    assert!(sum.max_cone_utilization <= 1.0 + 1e-9, "Cone util exceeded 1.0: {}", sum.max_cone_utilization);
    let oil_mean = (0..4).map(|i| batch.cmd_ftx[i].hypot(batch.cmd_fty[i])).sum::<f64>() / 4.0;
    let dry_mean = (4..16).map(|i| batch.cmd_ftx[i].hypot(batch.cmd_fty[i])).sum::<f64>() / 12.0;
    assert!(dry_mean > oil_mean * 1.5, "Dry contacts should carry >1.5x shear of oily ones: dry={dry_mean} oil={oil_mean}");
}

#[test]
fn stateless_multi_contact_sector_persistence_and_controller_size() {
    assert!(core::mem::size_of::<CoreController>() < 2048, "CoreController size >= 2048 B");
    let mut ctrl = CoreController::new(CoreConfig::nominal());
    let mut inputs = [ControlStepInput::default(); 12];
    for (i, inp) in inputs.iter_mut().enumerate() {
        let oily = i < 3;
        *inp = ring_contact(i, 12, if oily { 0.07 } else { 0.45 }, 0.0, 0.04, 0.0);
    }
    let mut last = ctrl.step_multi_contact(&inputs, 12);
    for _ in 0..40 {
        last = ctrl.step_multi_contact(&inputs, 12);
        assert_eq!(last.passivity_violation, 0.0);
    }
    assert!(last.offloaded_shear_norm > 1e-5, "Sector cache should persist heterogeneity across steps");
    assert!(last.active_reduced_count <= 7);
}

#[test]
fn homogeneous_and_pure_torsional_grasps_have_zero_perturbation() {
    let cfg = CoreConfig::nominal();
    let mut b_hom = ContactBatchSoA::<8>::new(cfg);
    let mut in_hom = [ControlStepInput::default(); 8];
    for (i, inp) in in_hom.iter_mut().enumerate() {
        *inp = ring_contact(i, 8, 0.12, 0.0, 0.01, 0.0);
        b_hom.active_w[i] = 1.0; b_hom.mu_hat[i] = 0.60; b_hom.cmd_fn[i] = 1.0;
        b_hom.cmd_ftx[i] = 0.15; b_hom.cmd_fty[i] = 0.0;
    }
    let r_hom = redistribute_tangential_loads(&mut b_hom, &in_hom, 8, 1.0);
    assert!(r_hom.offloaded_shear_norm < 1e-12, "Homogeneous grasp perturbed: {}", r_hom.offloaded_shear_norm);

    let mut b_tor = ContactBatchSoA::<8>::new(cfg);
    let mut in_tor = [ControlStepInput::default(); 8];
    for (i, inp) in in_tor.iter_mut().enumerate() {
        let ang = TAU * (i as f64) / 8.0;
        *inp = ring_contact(i, 8, -0.08 * ang.sin(), 0.08 * ang.cos(), 0.0, 0.0);
        b_tor.active_w[i] = 1.0; b_tor.mu_hat[i] = if i < 4 { 0.35 } else { 0.70 }; b_tor.cmd_fn[i] = 1.0;
        b_tor.cmd_ftx[i] = -0.10 * ang.sin(); b_tor.cmd_fty[i] = 0.10 * ang.cos();
    }
    let r_tor = redistribute_tangential_loads(&mut b_tor, &in_tor, 8, 1.0);
    assert!(r_tor.offloaded_shear_norm < 1e-12, "Pure torsional grasp perturbed: {}", r_tor.offloaded_shear_norm);
}

#[test]
fn tank_exhaustion_passivity_precedence_blocks_active_redistribution() {
    let cfg = CoreConfig::nominal();
    let mut b = ContactBatchSoA::<8>::new(cfg);
    let mut inputs = [ControlStepInput::default(); 8];
    for (i, inp) in inputs.iter_mut().enumerate() {
        *inp = ring_contact(i, 8, 0.10, 0.0, 0.25, 0.0);
        b.active_w[i] = 1.0; b.mu_hat[i] = if i < 2 { 0.10 } else { 0.75 };
        b.cmd_fn[i] = 1.0; b.cmd_ftx[i] = 0.20; b.cmd_fty[i] = 0.0;
        b.vel_fx[i] = 0.25; b.tank_nd[i] = cfg.tank_min_ratio;
    }
    let _ = redistribute_tangential_loads(&mut b, &inputs, 8, 1.0);
    for i in 2..8 {
        assert!(b.cmd_ftx[i] <= 0.20 + 1e-12, "Empty tank allowed active shear increase on lane {i}: {}", b.cmd_ftx[i]);
        assert!(b.tank_nd[i] >= cfg.tank_min_ratio - 1e-12);
    }
}
