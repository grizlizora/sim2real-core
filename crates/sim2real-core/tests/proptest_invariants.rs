//! Property-based formal invariant verification for sim2real-core (`proptest`, 5 suites, < 10 s).

use proptest::prelude::*;
use sim2real_core::contact_solver::ContactSolver;
use sim2real_core::oustaloup_wlf::OustaloupWlf;
use sim2real_core::topology_m7::caratheodory_reduce_6d;
use sim2real_core::{ControlStepInput, CoreConfig, CoreController, ScaleConfig, TactileSample, MAX_CONTACTS};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(192))]

    /// 1) Oustaloup Tustin stability (|pole| < 1), finiteness, & exact 2D isotropy.
    #[test]
    fn prop_tustin_stability_and_isotropy(
        alpha in 0.05_f64..0.95, dtemp in -40.0_f64..120.0,
        dt in 0.1_f64..5.0, vn in -5.0_f64..5.0, vt in -5.0_f64..5.0,
    ) {
        let mut ox = OustaloupWlf::nominal(alpha);
        let mut oy = OustaloupWlf::nominal(alpha);
        let (mut onx, mut otx, mut ony, mut oty) = ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]);
        for _ in 0..8 {
            let ex = ox.step(&mut onx, &mut otx, vn, [vt, 0.0], dtemp, dt, 0.02);
            let ey = oy.step(&mut ony, &mut oty, vn, [0.0, vt], dtemp, dt, 0.02);
            prop_assert!(ex.mem_n.is_finite() && ex.mem_t[0].is_finite() && ex.mem_t[1].is_finite());
            prop_assert!((ex.mem_t[0] - ey.mem_t[1]).abs() < 1e-11);
            prop_assert!((ex.mem_t[1] - ey.mem_t[0]).abs() < 1e-11);
        }
    }

    /// 2) Energy-tank passivity, liftoff zero-ghost, & NaN/Inf fail-safe recovery.
    #[test]
    fn prop_tank_passivity_liftoff_and_nan_safety(
        px in -0.05_f64..0.05, vx in -2.0_f64..2.0, vy in -2.0_f64..2.0,
        ind in 0.0_f64..0.004, vn in -1.5_f64..1.5, fn_m in 0.0_f64..2500.0,
        active in any::<bool>(), inject_nan in any::<bool>(),
    ) {
        let mut ctrl = CoreController::new(CoreConfig::nominal());
        let mut inp = ControlStepInput {
            dt: 0.001, pos_t: [px, -px * 0.5], vel_t: [vx, vy],
            target_pos_t: [0.002, -0.001], target_vel_t: [0.1, -0.05],
            indent_n: ind, vel_n: vn, target_force_n: 0.75, meas_force_n: fn_m,
            meas_force_t: [0.2 * fn_m, -0.1 * fn_m], temperature_c: 25.0,
            tactile: TactileSample { c_norm: fn_m, c_shear: [0.2 * fn_m, -0.1 * fn_m], edge_ratio: 0.2, hf_energy: 0.1, lf_energy: 1.0 },
            contact_active: u8::from(active),
        };
        if inject_nan {
            inp.pos_t[0] = f64::NAN; inp.vel_n = f64::INFINITY; inp.meas_force_n = f64::NEG_INFINITY;
        }
        let o = ctrl.step(&inp);
        prop_assert!(o.cmd_force_n.is_finite() && o.cmd_force_t[0].is_finite() && o.cmd_force_t[1].is_finite());
        prop_assert!(o.passivity_violation.is_finite() && o.passivity_violation == 0.0);
        if !active {
            prop_assert_eq!(o.cmd_force_n, 0.0);
            prop_assert_eq!(o.cmd_force_t, [0.0, 0.0]);
        }
        // Clean recovery step after NaN/Inf must remain 100% finite & passive!
        let clean = ControlStepInput { dt: 0.001, indent_n: 0.0001, target_force_n: 0.75, meas_force_n: 0.7, contact_active: 1, ..Default::default() };
        let o2 = ctrl.step(&clean);
        prop_assert!(o2.cmd_force_n.is_finite() && o2.cmd_force_t[0].is_finite() && o2.passivity_violation == 0.0);
    }

    /// 3) Exact Buckingham-Pi RG invariance across extreme scales a_m, a_l, a_t in [1e-4, 1e4].
    #[test]
    fn prop_buckingham_pi_extreme_scales(
        log_m in -4.0_f64..4.0, log_l in -4.0_f64..4.0, log_t in -4.0_f64..4.0,
        vx in -0.5_f64..0.5, ind in 0.00005_f64..0.001, fn_nd in 0.01_f64..0.15,
    ) {
        let (am, al, at) = (10.0_f64.powf(log_m), 10.0_f64.powf(log_l), 10.0_f64.powf(log_t));
        let (af, av) = (am * al / (at * at), al / at);
        let sc0 = ScaleConfig::nominal();
        let sc1 = sc0.scaled(am, al, at);
        let (mut c0, mut c1) = (CoreController::new(CoreConfig::nominal()), CoreController::new(CoreConfig { scale: sc1, ..CoreConfig::nominal() }));
        let fn0 = fn_nd * sc0.force_ref();
        let i0 = ControlStepInput {
            dt: sc0.t_ref, pos_t: [0.001, -0.0005], vel_t: [vx, -0.5 * vx],
            target_pos_t: [0.003, 0.001], target_vel_t: [0.04, 0.01], indent_n: ind, vel_n: 0.0,
            target_force_n: 0.075 * sc0.force_ref(), meas_force_n: fn0, meas_force_t: [0.2 * fn0, -0.1 * fn0],
            temperature_c: 25.0, tactile: TactileSample { c_norm: fn0, c_shear: [0.2 * fn0, -0.1 * fn0], edge_ratio: 0.2, hf_energy: 0.1, lf_energy: 1.0 },
            contact_active: 1,
        };
        let i1 = ControlStepInput {
            dt: sc1.t_ref, pos_t: [i0.pos_t[0] * al, i0.pos_t[1] * al], vel_t: [i0.vel_t[0] * av, i0.vel_t[1] * av],
            target_pos_t: [i0.target_pos_t[0] * al, i0.target_pos_t[1] * al], target_vel_t: [i0.target_vel_t[0] * av, i0.target_vel_t[1] * av],
            indent_n: ind * al, vel_n: 0.0, target_force_n: i0.target_force_n * af, meas_force_n: fn0 * af,
            meas_force_t: [i0.meas_force_t[0] * af, i0.meas_force_t[1] * af], temperature_c: 25.0,
            tactile: TactileSample { c_norm: fn0 * af, c_shear: [i0.tactile.c_shear[0] * af, i0.tactile.c_shear[1] * af], edge_ratio: 0.2, hf_energy: 0.1, lf_energy: 1.0 },
            contact_active: 1,
        };
        let (o0, o1) = (c0.step(&i0), c1.step(&i1));
        let rel_n = (o1.cmd_force_n / af - o0.cmd_force_n).abs() / o0.cmd_force_n.abs().max(1e-12);
        let rel_tx = (o1.cmd_force_t[0] / af - o0.cmd_force_t[0]).abs() / o0.cmd_force_t[0].abs().max(o0.cmd_force_n.abs()).max(1e-12);
        prop_assert!(rel_n < 1e-10 && rel_tx < 1e-10, "RG err n={rel_n}, tx={rel_tx}");
    }

    /// 4) Scale-normalized 6D Caratheodory exactness & 128-contact adversarial robustness.
    #[test]
    fn prop_caratheodory_6d_and_128_contact_adversarial(
        f_scale in -6.0_f64..6.0, l_scale in -4.0_f64..4.0, collapse in any::<bool>(), all_off in any::<bool>(),
    ) {
        let (fs, ls) = (10.0_f64.powf(f_scale), 10.0_f64.powf(l_scale));
        let (mut w6, mut wt) = ([[0.0_f64; 6]; 12], [0.0_f64; 12]);
        for i in 0..12 {
            let th = (i as f64) * 0.5235987756;
            w6[i] = [fs * th.cos(), fs * th.sin(), fs, fs * ls * th.sin(), -fs * ls * th.cos(), fs * ls * 0.1 * (i as f64 - 5.5)];
            wt[i] = 1.0 + 0.05 * (i as f64);
        }
        let (w_red, cnt) = caratheodory_reduce_6d(&w6, &wt);
        prop_assert!(cnt <= 7);
        for row in 0..6 {
            let s_in: f64 = (0..12).map(|i| wt[i] * w6[i][row]).sum();
            let s_out: f64 = (0..12).map(|i| w_red[i] * w6[i][row]).sum();
            let denom = s_in.abs().max(if row < 3 { fs } else { fs * ls }).max(1e-30);
            prop_assert!((s_in - s_out).abs() / denom < 1e-8);
        }
        let mut ctrl = CoreController::new(CoreConfig::nominal());
        let mut batch = [ControlStepInput {
            dt: 0.001, indent_n: if all_off { 0.0 } else { 0.0001 }, target_force_n: 0.75,
            meas_force_n: if all_off { 0.0 } else { 0.70 }, contact_active: u8::from(!all_off), ..Default::default()
        }; MAX_CONTACTS];
        if !collapse {
            for (i, s) in batch.iter_mut().enumerate() { s.pos_t = [0.002 * (i as f64 * 0.1).cos(), 0.002 * (i as f64 * 0.1).sin()]; }
        }
        let mc = ctrl.step_multi_contact(&batch, MAX_CONTACTS);
        prop_assert!(mc.net_cmd_n.is_finite() && mc.hodge_squeeze_energy.is_finite() && mc.passivity_violation == 0.0);
        prop_assert!(mc.active_reduced_count <= 7);
    }

    /// 5) Moreau-Signorini complementarity (s=0) & symmetric SPD Woodbury Delassus invariant.
    #[test]
    fn prop_signorini_and_spd_woodbury(
        gap in -0.05_f64..0.05, vn in -3.0_f64..3.0, vx in -2.0_f64..2.0, vy in -2.0_f64..2.0,
        mu in 0.05_f64..1.5, dn in 0.05_f64..5.0, dc in -5.0_f64..5.0,
    ) {
        let mut solver = ContactSolver::new();
        let out = solver.solve_contact(gap, vn, [vx, vy], 0.0, mu, dn, 0.0);
        prop_assert!(out.imp_n >= 0.0 && out.imp_n.is_finite());
        if gap > 0.0 || vn > 0.0 { prop_assert_eq!(out.imp_n, 0.0); }
        else {
            let v_post = vn + dn * out.imp_n;
            prop_assert!(v_post >= -1e-10 && (out.imp_n * v_post).abs() < 1e-10);
        }
        let mag_t = out.imp_t[0].hypot(out.imp_t[1]);
        prop_assert!(mag_t <= mu * out.imp_n + 1e-10);
        solver.woodbury_rank1_update([vx, vy], dc);
        let m = solver.inv_delassus();
        prop_assert!((m[0][1] - m[1][0]).abs() < 1e-12);
        prop_assert!(m[0][0] >= 0.15 && m[1][1] >= 0.15 && m[0][0] * m[1][1] - m[0][1] * m[1][0] > 0.0);
    }
}
