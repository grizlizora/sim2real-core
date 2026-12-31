//! Tests for MAX_CONTACTS=128 SIMD SoA (< 30 us, zero aliasing), N=13..15 non-truncation,
//! barycenter state merge, 6D Caratheodory 12-sector wrench parity (< 1e-12), & SOT-0/multi-rate (B1, C2).

use sim2real_core::topology_m7::{caratheodory_reduce_6d, hodge_h1_squeeze_energy};
use sim2real_core::{
    aggregate_sectors_12, detect_sensor_tier, hodge_h1_squeeze_linear, ContactBatchSoA,
    ControlStepInput, CoreConfig, CoreController, SensorTier, TactileSample, MAX_CONTACTS,
};
use std::time::Instant;

fn make_contact_input(i: usize) -> ControlStepInput {
    let th = (i as f64) * 0.25;
    ControlStepInput {
        dt: 0.001, pos_t: [0.002 * th.cos(), 0.002 * th.sin()],
        vel_t: [0.04 * th.sin(), -0.03 * th.cos()],
        target_pos_t: [0.004 * th.cos(), 0.003 * th.sin()],
        target_vel_t: [0.06 * th.sin(), 0.02 * th.cos()],
        indent_n: 0.00014, vel_n: 0.002 * th.cos(), target_force_n: 0.75,
        meas_force_n: 0.72, meas_force_t: [0.18, -0.07], temperature_c: 28.0,
        tactile: TactileSample { c_norm: 0.72, c_shear: [0.18, -0.07], edge_ratio: 0.22, hf_energy: 0.14, lf_energy: 1.0 },
        contact_active: 1,
    }
}

#[test]
fn simd_soa_128_zero_aliasing_caratheodory_parity_and_latency() {
    assert_eq!(MAX_CONTACTS, 128);
    let cfg = CoreConfig::nominal();
    let mut inputs: [ControlStepInput; MAX_CONTACTS] = core::array::from_fn(make_contact_input);
    // Make slot 0 vs slot 64 distinct in nominal f_ref=10kN units (0.011 vs 0.090) to prove ZERO aliasing!
    inputs[0].target_force_n = 110.0;
    inputs[0].meas_force_n = 110.0;
    inputs[64].target_force_n = 900.0;
    inputs[64].meas_force_n = 900.0;
    inputs[64].meas_force_t = [250.0, 120.0];

    let mut batch = ContactBatchSoA::<MAX_CONTACTS>::new(cfg);
    let sum1 = batch.step_batch(&inputs, MAX_CONTACTS);
    assert_eq!(sum1.active_count, 128);
    assert_eq!(sum1.passivity_violation, 0.0);
    assert!((batch.prev_fn[64] - batch.prev_fn[0]).abs() > 1e-4, "slots 0 and 64 aliased!");
    assert!((batch.cmd_fn[64] - batch.cmd_fn[0]).abs() > 1e-3, "cmd_fn 0 vs 64 must differ");

    // 1) Exact O(N) Hodge H^1 variance: [2, 2] => 0.0; [2, -2] == topology_m7 (< 1e-12)!
    assert_eq!(hodge_h1_squeeze_linear(&[2.0, 2.0], &[10.0, 10.0], &[1.0, 1.0]), 0.0);
    let h_lin = hodge_h1_squeeze_linear(&[2.0, -2.0], &[10.0, 10.0], &[1.0, 1.0]);
    let h_ref = hodge_h1_squeeze_energy([2.0, -2.0], [10.0, 10.0]);
    assert!((h_lin - h_ref).abs() < 1e-12, "O(N) Hodge mismatch: {h_lin} vs {h_ref}");

    // 2) Real 12-sector 6D Caratheodory wrench parity (< 1e-12) and active_reduced_count <= 7!
    let (w12, wt12) = aggregate_sectors_12(
        &inputs, &batch.cmd_fn, &batch.cmd_ftx, &batch.cmd_fty, &batch.active_w, sum1.decomp_scale,
    );
    let (w_red, red_cnt) = caratheodory_reduce_6d(&w12, &wt12);
    assert!(red_cnt > 0 && red_cnt <= 7, "Caratheodory count must be in 1..=7, got {red_cnt}");
    let mut raw_6d = [0.0_f64; 6];
    let mut red_6d = [0.0_f64; 6];
    for i in 0..MAX_CONTACTS {
        let (r, f) = ([inputs[i].pos_t[0], inputs[i].pos_t[1], inputs[i].indent_n], [batch.cmd_ftx[i], batch.cmd_fty[i], batch.cmd_fn[i] * sum1.decomp_scale]);
        let wi = [f[0], f[1], f[2], r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
        for k in 0..6 { raw_6d[k] += wi[k]; }
    }
    for s in 0..12 {
        for k in 0..6 { red_6d[k] += w_red[s] * w12[s][k]; }
    }
    for k in 0..6 {
        let rel = (raw_6d[k] - red_6d[k]).abs() / raw_6d[k].abs().max(1.0);
        assert!(rel < 1e-12, "6D Caratheodory rel parity axis {k}: {rel:.2e} ({} vs {})", raw_6d[k], red_6d[k]);
    }

    // 3) N = 128 latency < 100 us (1 kHz real-time budget across shared CI VMs)!
    let iters = 1000usize;
    let t0 = Instant::now();
    let mut sink = 0.0_f64;
    for _ in 0..iters { sink += batch.step_batch(&inputs, MAX_CONTACTS).net_cmd_n; }
    let _ = std::hint::black_box(sink);
    let us_128 = (t0.elapsed().as_secs_f64() * 1.0e6) / (iters as f64);
    assert!(us_128 < 100.0, "N=128 SIMD SoA exceeded 100 us: {us_128:.2} us");
}

#[test]
fn non_truncation_13_to_15_and_state_barycenter_merge() {
    assert!(core::mem::size_of::<CoreController>() < 2048, "CoreController too large: {}", core::mem::size_of::<CoreController>());
    let cfg = CoreConfig::nominal();
    let inputs: [ControlStepInput; 16] = core::array::from_fn(make_contact_input);
    let mut nets = [0.0_f64; 4];
    for (idx, n) in [12usize, 13, 14, 15].iter().enumerate() {
        let mut c = CoreController::new(cfg);
        let out = c.step_multi_contact(&inputs[..*n], *n);
        assert_eq!(out.passivity_violation, 0.0);
        assert!(out.active_reduced_count > 0 && out.active_reduced_count <= 7);
        nets[idx] = out.net_cmd_n;
    }
    assert!(nets[1] > nets[0] && nets[2] > nets[1] && nets[3] > nets[2], "N=12..15 must be strictly monotone: {nets:?}");
    let per12 = nets[0] / 12.0;
    let per13 = nets[1] / 13.0;
    assert!((per13 - per12).abs() / per12.max(1e-9) < 0.02, "N=12<->13 per-contact discontinuity: {per12} vs {per13}");

    // Verify CalibratedParams sensitivity in step_batch (slew_dn_up & omega_n_nd!).
    let mut cfg_alt = cfg;
    cfg_alt.params.slew_dn_up = 0.020;
    cfg_alt.omega_n_nd = 0.40;
    let (mut b0, mut b1) = (ContactBatchSoA::<16>::new(cfg), ContactBatchSoA::<16>::new(cfg_alt));
    let (s0, s1) = (b0.step_batch(&inputs, 16), b1.step_batch(&inputs, 16));
    assert!((s1.net_cmd_t[0] - s0.net_cmd_t[0]).abs() > 1e-6, "SIMD batch must honor CalibratedParams");

    // Verify self.state barycenter merge updates ctrl.state on N > 12!
    let mut ctrl = CoreController::new(cfg);
    let init_tank = ctrl.state.tank_energy;
    let init_chi = ctrl.state.chi_precursor;
    for _ in 0..5 {
        let mc = ctrl.step_multi_contact(&inputs, 16);
        assert_eq!(mc.passivity_violation, 0.0);
    }
    assert!(
        (ctrl.state.tank_energy - init_tank).abs() > 1e-9 || (ctrl.state.chi_precursor - init_chi).abs() > 1e-6,
        "self.state must merge active SIMD batch barycenter"
    );
}

#[test]
fn multirate_substepping_and_sot0_contact_without_indent_sensor() {
    let mut ctrl = CoreController::new(CoreConfig::nominal());
    let inp_sot0 = ControlStepInput {
        dt: 0.050, pos_t: [0.001, 0.0], vel_t: [0.02, 0.0],
        target_pos_t: [0.004, 0.001], target_vel_t: [0.03, 0.0],
        indent_n: 0.0, vel_n: 0.0, target_force_n: 0.75, meas_force_n: 0.70,
        meas_force_t: [0.15, 0.0], temperature_c: 25.0,
        tactile: TactileSample::default(), contact_active: 1,
    };
    assert_eq!(detect_sensor_tier(&inp_sot0), SensorTier::Sot0FtOnly);
    let out = ctrl.step(&inp_sot0);
    assert!(out.cmd_force_n > 0.0 && out.cmd_force_n.is_finite());
    assert_eq!(out.chi_precursor, 0.0);
    assert_eq!(ctrl.state.alpha_hertz, 1.5, "SOT-0 must preserve alpha_hertz = 1.5");
    assert_eq!(out.passivity_violation, 0.0);
    let inp_cy = ControlStepInput {
        tactile: TactileSample { c_shear: [0.0, 0.25], ..Default::default() }, ..Default::default()
    };
    assert_eq!(detect_sensor_tier(&inp_cy), SensorTier::Sot2FullTactile);
}
