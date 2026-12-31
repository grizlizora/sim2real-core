//! Optional Market Protocols (Zenoh ROS2 CDR_LE 188B + tonic HTTP/2 gRPC, C1).
//! Zero heavy dependencies in default build; multi-thread tokio & clean shutdown when enabled.

use crate::udp_codec::parse_udp_binary;
use sim2real_core::{ControlStepInput, ControlStepOutput, CoreConfig};
use std::net::SocketAddr;
use std::sync::{atomic::AtomicBool, Arc};

/// ROS 2 / rmw_zenoh CDR_LE encapsulated ControlStepInput size: 4B CDR header + 184B payload = 188B.
pub const CDR_LE_HEADER: [u8; 4] = [0x00, 0x01, 0x00, 0x00];
pub const CDR_LE_INPUT_LEN: usize = 4 + core::mem::size_of::<ControlStepInput>();

/// Zero-heap ROS 2 CDR_LE encoder for ControlStepInput (188 bytes).
pub fn encode_cdr_le_input(inp: &ControlStepInput) -> [u8; CDR_LE_INPUT_LEN] {
    let mut buf = [0u8; CDR_LE_INPUT_LEN];
    buf[0..4].copy_from_slice(&CDR_LE_HEADER);
    let vals: [f64; 22] = [
        inp.dt, inp.pos_t[0], inp.pos_t[1], inp.vel_t[0], inp.vel_t[1],
        inp.target_pos_t[0], inp.target_pos_t[1], inp.target_vel_t[0], inp.target_vel_t[1],
        inp.indent_n, inp.vel_n, inp.target_force_n, inp.meas_force_n,
        inp.meas_force_t[0], inp.meas_force_t[1], inp.temperature_c,
        inp.tactile.c_norm, inp.tactile.c_shear[0], inp.tactile.c_shear[1],
        inp.tactile.edge_ratio, inp.tactile.hf_energy, inp.tactile.lf_energy,
    ];
    for (i, v) in vals.iter().enumerate() {
        let o = 4 + i * 8;
        buf[o..o + 8].copy_from_slice(&v.to_le_bytes());
    }
    buf[4 + 176] = inp.contact_active;
    buf
}

/// Zero-heap ROS 2 CDR_LE decoder for ControlStepInput (validates 4B CDR_LE header).
pub fn decode_cdr_le_input(bytes: &[u8]) -> Option<ControlStepInput> {
    if bytes.len() != CDR_LE_INPUT_LEN || bytes[0..4] != CDR_LE_HEADER { return None; }
    parse_udp_binary(&bytes[4..])
}

/// Zero-heap little-endian encoder for ControlStepOutput (152 bytes) over Zenoh/gRPC wire.
pub fn encode_output_le(o: &ControlStepOutput) -> [u8; 152] {
    let mut buf = [0u8; 152];
    let vals: [f64; 17] = [
        o.cmd_force_n, o.cmd_force_t[0], o.cmd_force_t[1], o.wrench.cons_n,
        o.wrench.diss_t[0], o.wrench.diss_t[1], o.wrench.mem_n, o.wrench.mem_t[0], o.wrench.mem_t[1],
        o.wrench.res_perp[0], o.wrench.res_perp[1], o.wrench.res_perp[2], o.wrench.res_perp[3],
        o.chi_precursor, o.yield_index, o.abf_index, o.ep2_kappa,
    ];
    for (i, v) in vals.iter().enumerate() { buf[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes()); }
    buf[136] = o.probing_active;
    buf[137] = o.lex_level;
    buf[144..152].copy_from_slice(&o.passivity_violation.to_le_bytes());
    buf
}

pub fn check_zenoh_available() -> Result<(), String> {
    #[cfg(feature = "zenoh")] { Ok(()) }
    #[cfg(not(feature = "zenoh"))] { Err("protocol 'zenoh' requires `--features zenoh` (fail-closed)".to_string()) }
}

pub fn check_grpc_available() -> Result<(), String> {
    #[cfg(feature = "grpc")] { Ok(()) }
    #[cfg(not(feature = "grpc"))] { Err("protocol 'grpc' requires `--features grpc` (fail-closed)".to_string()) }
}

#[cfg(feature = "zenoh")]
pub fn spawn_zenoh_worker_with_config(
    cfg: zenoh::Config, ready_tx: Option<std::sync::mpsc::Sender<Result<(), String>>>, stop: Arc<AtomicBool>,
) -> Result<std::thread::JoinHandle<()>, String> {
    spawn_zenoh_worker_full(cfg, ready_tx, stop, CoreConfig::nominal())
}

#[cfg(feature = "zenoh")]
pub fn spawn_zenoh_worker_full(
    cfg: zenoh::Config, ready_tx: Option<std::sync::mpsc::Sender<Result<(), String>>>,
    stop: Arc<AtomicBool>, core_cfg: CoreConfig,
) -> Result<std::thread::JoinHandle<()>, String> {
    use core::sync::atomic::Ordering;
    use sim2real_core::CoreController;
    use std::time::Duration;
    Ok(std::thread::spawn(move || {
        let Ok(rt) = tokio::runtime::Builder::new_multi_thread().worker_threads(1).enable_all().build() else {
            if let Some(tx) = ready_tx { let _ = tx.send(Err("tokio runtime build failed".into())); }
            return;
        };
        rt.block_on(async move {
            let session = match zenoh::open(cfg).await {
                Ok(s) => s, Err(e) => { if let Some(tx) = ready_tx { let _ = tx.send(Err(format!("zenoh open: {e}"))); } return; }
            };
            let sub = match session.declare_subscriber("sim2real/in").await {
                Ok(s) => s, Err(e) => { if let Some(tx) = ready_tx { let _ = tx.send(Err(format!("zenoh sub: {e}"))); } let _ = session.close().await; return; }
            };
            let pub_out = match session.declare_publisher("sim2real/out").await {
                Ok(p) => p, Err(e) => { if let Some(tx) = ready_tx { let _ = tx.send(Err(format!("zenoh pub: {e}"))); } let _ = session.close().await; return; }
            };
            if let Some(tx) = ready_tx { let _ = tx.send(Ok(())); }
            let mut ctrl = CoreController::new(core_cfg);
            while !stop.load(Ordering::Relaxed) {
                if let Ok(Ok(sample)) = tokio::time::timeout(Duration::from_millis(50), sub.recv_async()).await {
                    if let Some(inp) = decode_cdr_le_input(&sample.payload().to_bytes()) {
                        let wire = encode_output_le(&ctrl.step(&inp));
                        let _ = pub_out.put(&wire[..]).await;
                    }
                }
            }
            let _ = session.close().await;
        });
    }))
}

#[cfg(feature = "zenoh")]
pub fn spawn_zenoh_worker(stop: Arc<AtomicBool>, core_cfg: CoreConfig) -> Result<std::thread::JoinHandle<()>, String> {
    spawn_zenoh_worker_full(zenoh::Config::default(), None, stop, core_cfg)
}

#[cfg(not(feature = "zenoh"))]
pub fn spawn_zenoh_worker(_stop: Arc<AtomicBool>, _core_cfg: CoreConfig) -> Result<std::thread::JoinHandle<()>, String> {
    Err("protocol 'zenoh' requires `--features zenoh` (fail-closed)".to_string())
}

#[cfg(feature = "grpc")]
pub fn spawn_grpc_worker(bind: String, port: u16, stop: Arc<AtomicBool>, core_cfg: CoreConfig) -> Result<(SocketAddr, std::thread::JoinHandle<()>), String> {
    crate::grpc_svc::spawn_tonic_server_with_config(bind, port, stop, core_cfg)
}

#[cfg(not(feature = "grpc"))]
pub fn spawn_grpc_worker(_bind: String, _port: u16, _stop: Arc<AtomicBool>, _core_cfg: CoreConfig) -> Result<(SocketAddr, std::thread::JoinHandle<()>), String> {
    Err("protocol 'grpc' requires `--features grpc` (fail-closed)".to_string())
}
