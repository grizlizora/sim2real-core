//! Isolated RT Data Plane (dedicated 1 kHz UDP + lock-free SHM thread) & Non-RT HTTP/WS Control Plane.

use crate::proto_ext::{check_grpc_available, check_zenoh_available, spawn_grpc_worker, spawn_zenoh_worker};
use crate::shm_ring::MappedShmRing;
use crate::udp_codec::{parse_udp_zero_heap, BINARY_UDP_PACKET_LEN};
use crate::ws_http::handle_tcp_client;
use sim2real_core::{ContactState, CoreConfig, CoreController};
use std::io::Write;
use std::net::{TcpListener, UdpSocket};
use std::path::Path;
use std::sync::{atomic::{AtomicBool, Ordering}, Arc};
use std::time::Duration;

#[derive(Debug, Clone, Copy, Default)]
pub struct ProtoSet {
    pub udp: bool, pub http: bool, pub ws: bool, pub shm: bool, pub zenoh: bool, pub grpc: bool,
}

pub fn parse_protocols(proto: &str) -> Result<ProtoSet, String> {
    let mut ps = ProtoSet::default();
    for tok in proto.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match tok {
            "udp" => ps.udp = true,
            "http" => ps.http = true,
            "ws" => ps.ws = true,
            "shm" => ps.shm = true,
            "zenoh" => { check_zenoh_available()?; ps.zenoh = true; }
            "grpc" => { check_grpc_available()?; ps.grpc = true; }
            other => return Err(format!("unsupported protocol '{other}': supports [udp, http, ws, shm, zenoh*, grpc*]")),
        }
    }
    if !(ps.udp || ps.http || ps.ws || ps.shm || ps.zenoh || ps.grpc) {
        return Err("no protocol specified; pass --proto udp,http,ws,shm".to_string());
    }
    Ok(ps)
}

pub fn run_serve(proto: &str, bind: &str, port: u16, rate_hz: u32, shm_path: Option<&str>, once: bool, cfg: CoreConfig) -> Result<(), String> {
    let ps = parse_protocols(proto)?;
    let dt = 1.0 / (rate_hz.max(1) as f64);
    let udp = if ps.udp {
        let s = UdpSocket::bind((bind, port)).map_err(|e| format!("udp bind {bind}:{port}: {e}"))?;
        let _ = s.set_nonblocking(true); Some(s)
    } else { None };
    let tcp_req = if port == 0 { 0 } else { port.saturating_add(1) };
    let tcp = if ps.http || ps.ws {
        let l = TcpListener::bind((bind, tcp_req)).map_err(|e| format!("http/ws bind {bind}:{tcp_req}: {e}"))?;
        let _ = l.set_nonblocking(true); Some(l)
    } else { None };
    let shm_file = shm_path.unwrap_or("/tmp/sim2real_core.shm");
    let shm = if ps.shm { Some(MappedShmRing::open_or_create(Path::new(shm_file), true)?) } else { None };
    let udp_port = udp.as_ref().and_then(|s| s.local_addr().ok()).map(|a| a.port()).unwrap_or(0);
    let tcp_port = tcp.as_ref().and_then(|l| l.local_addr().ok()).map(|a| a.port()).unwrap_or(0);
    println!(
        "{{\"status\":\"listening\",\"bind\":\"{bind}\",\"proto\":\"{proto}\",\"udp_port\":{udp_port},\"http_ws_port\":{tcp_port},\"shm\":\"{}\",\"rate_hz\":{rate_hz},\"state_bytes\":{},\"udp_bin_bytes\":{BINARY_UDP_PACKET_LEN}}}",
        if ps.shm { shm_file } else { "" }, core::mem::size_of::<ContactState>()
    );
    if once {
        let mut c = CoreController::new(cfg);
        let o = c.step(&parse_udp_zero_heap(b"0,0,0,0,0.003,0,0.75,0.72,0.0001,0,0.1,1", dt));
        println!("{{\"self_test_step\":true,\"cmd_force_n\":{:.6},\"cmd_force_t\":[{:.6},{:.6}],\"passivity_violation\":{:.6}}}",
            o.cmd_force_n, o.cmd_force_t[0], o.cmd_force_t[1], o.passivity_violation);
        return Ok(());
    }
    let stop = Arc::new(AtomicBool::new(false));
    let _zenoh_h = if ps.zenoh { Some(spawn_zenoh_worker(Arc::clone(&stop), cfg)?) } else { None };
    let grpc_req = if port == 0 { 0 } else { port.saturating_add(2) };
    let _grpc_h = if ps.grpc {
        let (_addr, h) = spawn_grpc_worker(bind.to_string(), grpc_req, Arc::clone(&stop), cfg)?;
        Some(h)
    } else { None };
    let stop_rt = Arc::clone(&stop);
    let sleep_us = (1_000_000 / rate_hz.max(10)) as u64;
    // Dedicated OS thread for RT 1 kHz Data Plane (UDP + SHM): HTTP/WS NEVER stalls 1 kHz RT!
    let rt_handle = if udp.is_some() || shm.is_some() {
        Some(std::thread::spawn(move || {
            let mut rt_ctrl = CoreController::new(cfg);
            let (mut rx_buf, mut tx_buf) = ([0u8; 256], [0u8; 128]);
            while !stop_rt.load(Ordering::Relaxed) {
                let mut did_work = false;
                if let Some(ref sock) = udp {
                    if let Ok((n, peer)) = sock.recv_from(&mut rx_buf) {
                        did_work = true;
                        let o = rt_ctrl.step(&parse_udp_zero_heap(&rx_buf[..n], dt));
                        let mut cur = std::io::Cursor::new(&mut tx_buf[..]);
                        if writeln!(cur, "{:.6},{:.6},{:.6},{:.6},{}", o.cmd_force_n, o.cmd_force_t[0], o.cmd_force_t[1], o.chi_precursor, o.lex_level).is_ok() {
                            let len = cur.position() as usize;
                            let _ = sock.send_to(&tx_buf[..len], peer);
                        }
                    }
                }
                if let Some(ref mapped) = shm {
                    while let Some(inp) = mapped.ring().try_pop_input() {
                        did_work = true;
                        let _ = mapped.ring().try_push_output(rt_ctrl.step(&inp));
                    }
                }
                if !did_work { std::thread::sleep(Duration::from_micros(sleep_us.min(1000))); }
            }
        }))
    } else { None };
    let mut ctl_ctrl = CoreController::new(cfg);
    loop {
        if let Some(ref listener) = tcp {
            if let Ok((mut stream, _)) = listener.accept() {
                let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
                handle_tcp_client(&mut stream, &mut ctl_ctrl, dt, ps.ws);
            }
        }
        std::thread::sleep(Duration::from_millis(2));
        if rt_handle.as_ref().is_some_and(|h| h.is_finished()) { stop.store(true, Ordering::Relaxed); break; }
    }
    Ok(())
}
