//! End-to-end lock-free SPSC Shared Memory Ring & ROS 2 CDR_LE 188B codec tests (C1).

use core::mem::size_of;
use sim2real_cli::proto_ext::{decode_cdr_le_input, encode_cdr_le_input, CDR_LE_INPUT_LEN};
use sim2real_cli::shm_ring::{MappedShmRing, Sim2RealShmRing};
use sim2real_core::{ControlStepInput, TactileSample};
use std::path::PathBuf;

#[test]
fn lock_free_spsc_shm_ring_end_to_end_and_l1d_size() {
    let ring_bytes = size_of::<Sim2RealShmRing>();
    assert!(ring_bytes <= 24 * 1024, "SHM ring exceeded L1d budget: {ring_bytes} B");

    let path: PathBuf = std::env::temp_dir().join(format!("sim2real_shm_test_{}.bin", std::process::id()));
    #[cfg(not(unix))]
    {
        assert!(MappedShmRing::open_or_create(&path, true).is_err());
    }
    #[cfg(unix)]
    {
    use sim2real_cli::shm_ring::SHM_MAGIC;
    use sim2real_core::{CoreConfig, CoreController};
    use std::sync::Arc;
    use std::time::Instant;
    let prod = match MappedShmRing::open_or_create(&path, true) {
        Ok(p) => p,
        Err(e) => { assert_eq!(e, ""); return; }
    };
    assert_eq!(prod.ring().hdr.magic, SHM_MAGIC);
    let cons = match MappedShmRing::open_or_create(&path, false) {
        Ok(c) => Arc::new(c),
        Err(e) => { assert_eq!(e, ""); return; }
    };
    let cons_rt = Arc::clone(&cons);

    const N_FRAMES: usize = 400;
    let rt_thread = std::thread::spawn(move || {
        let mut ctrl = CoreController::new(CoreConfig::nominal());
        let mut done = 0usize;
        while done < N_FRAMES {
            if let Some(inp) = cons_rt.ring().try_pop_input() {
                let out = ctrl.step(&inp);
                while !cons_rt.ring().try_push_output(out) { std::hint::spin_loop(); }
                done += 1;
            } else {
                std::hint::spin_loop();
            }
        }
    });

    let t0 = Instant::now();
    let mut pass_viol = 0.0_f64;
    for k in 0..N_FRAMES {
        let inp = ControlStepInput {
            dt: 0.001, pos_t: [0.001 * ((k % 10) as f64), 0.0], vel_t: [0.02, 0.0],
            target_pos_t: [0.004, 0.001], target_vel_t: [0.03, 0.0],
            indent_n: 0.00012, vel_n: 0.0, target_force_n: 0.75, meas_force_n: 0.72,
            meas_force_t: [0.15, -0.02], temperature_c: 26.0,
            tactile: TactileSample { c_norm: 0.72, c_shear: [0.15, -0.02], edge_ratio: 0.14, hf_energy: 0.08, lf_energy: 1.0 },
            contact_active: 1,
        };
        while !prod.ring().try_push_input(inp) { std::hint::spin_loop(); }
        let out = loop {
            if let Some(o) = prod.ring().try_pop_output() { break o; }
            std::hint::spin_loop();
        };
        assert!(out.cmd_force_n.is_finite() && out.cmd_force_n >= 0.0);
        pass_viol += out.passivity_violation;
    }
    assert!(rt_thread.join().is_ok());
    let us_per_rtt = (t0.elapsed().as_secs_f64() * 1.0e6) / (N_FRAMES as f64);
    assert_eq!(pass_viol, 0.0);
    assert!(us_per_rtt < 500.0, "SHM RTT too slow: {us_per_rtt:.2} us");
    let _ = std::fs::remove_file(&path);
    }
}

#[test]
fn ros2_cdr_le_188b_wire_codec_roundtrip() {
    assert_eq!(CDR_LE_INPUT_LEN, 188);
    let inp = ControlStepInput {
        dt: 0.001, pos_t: [0.002, -0.001], vel_t: [0.05, -0.02],
        target_pos_t: [0.005, 0.002], target_vel_t: [0.08, 0.01],
        indent_n: 0.00015, vel_n: 0.003, target_force_n: 0.80, meas_force_n: 0.76,
        meas_force_t: [0.18, -0.04], temperature_c: 29.5,
        tactile: TactileSample { c_norm: 0.76, c_shear: [0.18, -0.04], edge_ratio: 0.22, hf_energy: 0.14, lf_energy: 2.35 },
        contact_active: 1,
    };
    let wire = encode_cdr_le_input(&inp);
    let dec_opt = decode_cdr_le_input(&wire);
    assert!(dec_opt.is_some(), "valid CDR_LE 188B frame");
    if let Some(dec) = dec_opt {
        assert_eq!(dec.dt, inp.dt);
        assert_eq!(dec.tactile.lf_energy, 2.35);
        assert_eq!(dec.contact_active, 1);
    }
    let mut bad = wire;
    bad[1] = 0xFF;
    assert!(decode_cdr_le_input(&bad).is_none());
}
