//! Integration tests for fail-closed CLI, zero-heap UDP, real HTTP router, & RFC-6455 WS.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, UdpSocket};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

fn bin_path() -> &'static str { env!("CARGO_BIN_EXE_sim2real") }

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) { let _ = self.0.kill(); let _ = self.0.wait(); }
}

fn parse_u16_field(line: &str, key: &str) -> u16 {
    let pat = format!("\"{key}\":");
    line.find(&pat).and_then(|i| {
        let rest = &line[i + pat.len()..];
        let end = rest.find([',', '}']).unwrap_or(rest.len());
        rest[..end].trim().parse::<u16>().ok()
    }).unwrap_or(0)
}

#[test]
fn cli_rejects_unknown_suite_and_unbuilt_protocols_fail_closed() {
    let s = Command::new(bin_path()).args(["bench", "--suite", "mujoco_unbuilt"]).output();
    assert!(s.is_ok());
    if let Ok(out) = s { assert_eq!(out.status.code(), Some(2)); }
    #[cfg(not(feature = "zenoh"))]
    {
        let p = Command::new(bin_path()).args(["serve", "--proto", "zenoh", "--once"]).output();
        assert!(p.is_ok());
        if let Ok(out) = p { assert_eq!(out.status.code(), Some(2)); }
    }
    #[cfg(not(feature = "grpc"))]
    {
        let p = Command::new(bin_path()).args(["serve", "--proto", "grpc", "--once"]).output();
        assert!(p.is_ok());
        if let Ok(out) = p { assert_eq!(out.status.code(), Some(2)); }
    }
    let bad = Command::new(bin_path()).args(["serve", "--proto", "unknown_proto", "--once"]).output();
    assert!(bad.is_ok());
    if let Ok(out) = bad { assert_eq!(out.status.code(), Some(2)); }
}

#[test]
fn live_udp_http_routing_and_rfc6455_websocket_handshake() {
    let mut guard = match Command::new(bin_path())
        .args(["serve", "--proto", "udp,http,ws", "--bind", "127.0.0.1", "--port", "0", "--rate", "1000"])
        .stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()
    {
        Ok(c) => ChildGuard(c),
        Err(e) => panic!("spawn serve failed: {e}"),
    };
    let mut banner = String::new();
    if let Some(out) = guard.0.stdout.take() {
        let _ = BufReader::new(out).read_line(&mut banner);
    }
    assert!(banner.contains("\"listening\""), "Server failed to bind: {banner}");
    let udp_port = parse_u16_field(&banner, "udp_port");
    let tcp_port = parse_u16_field(&banner, "http_ws_port");
    assert!(udp_port > 0 && tcp_port > 0, "Invalid ephemeral ports: {banner}");

    // 1) Zero-heap CSV + exact 184-byte little-endian binary ControlStepInput UDP packet exchange.
    if let Ok(sock) = UdpSocket::bind("127.0.0.1:0") {
        let _ = sock.set_read_timeout(Some(Duration::from_millis(500)));
        let _ = sock.send_to(b"0,0,0,0,0.004,0,0.75,0.72,0.0001,0,0.12,1", ("127.0.0.1", udp_port));
        let mut buf = [0u8; 128];
        assert!(sock.recv(&mut buf).unwrap_or(0) > 10, "CSV UDP did not return reply");

        let mut pkt = [0u8; core::mem::size_of::<sim2real_core::ControlStepInput>()];
        assert_eq!(pkt.len(), 184, "ControlStepInput ABI size must be 184 bytes");
        let vals: [f64; 22] = [
            0.001, 0.001, 0.0, 0.02, -0.01, 0.004, 0.001, 0.03, 0.0, 0.00012, 0.0,
            0.75, 0.72, 0.15, -0.04, 27.5, 0.72, 0.15, -0.04, 0.18, 0.09, 2.45,
        ];
        for (i, v) in vals.iter().enumerate() { pkt[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes()); }
        pkt[176] = 1;
        let _ = sock.send_to(&pkt, ("127.0.0.1", udp_port));
        let nb = sock.recv(&mut buf).unwrap_or(0);
        let reply = String::from_utf8_lossy(&buf[..nb]);
        assert!(nb > 10 && reply.split(',').count() == 5, "Binary UDP reply invalid: {reply}");
    }
    // 2) Real HTTP POST /v1/step & 404 check.
    if let Ok(mut s) = TcpStream::connect(("127.0.0.1", tcp_port)) {
        let body = "{\"tx\":0.004,\"target_force_n\":0.75}";
        let req = format!("POST /v1/step HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}", body.len());
        let _ = s.write_all(req.as_bytes());
        let mut resp = String::new();
        let _ = s.read_to_string(&mut resp);
        assert!(resp.contains("200 OK") && resp.contains("cmd_force_n"), "POST /v1/step failed: {resp}");
    }
    if let Ok(mut s) = TcpStream::connect(("127.0.0.1", tcp_port)) {
        let _ = s.write_all(b"GET /v1/nonexistent HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let mut resp = String::new();
        let _ = s.read_to_string(&mut resp);
        assert!(resp.contains("404 Not Found"), "Unknown route should 404: {resp}");
    }
    // 3) Real RFC-6455 WebSocket upgrade handshake check (official RFC test vector key!).
    if let Ok(mut s) = TcpStream::connect(("127.0.0.1", tcp_port)) {
        let _ = s.set_read_timeout(Some(Duration::from_millis(500)));
        let ws_req = concat!(
            "GET /v1/stream HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n",
            "Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        let _ = s.write_all(ws_req.as_bytes());
        let mut hdr = [0u8; 256];
        let n = s.read(&mut hdr).unwrap_or(0);
        let hs = String::from_utf8_lossy(&hdr[..n]);
        assert!(hs.contains("101 Switching Protocols"), "WS upgrade failed: {hs}");
        assert!(hs.contains("s3pPLMBiTxaQ9kYGzzhZRbK+xOo="), "RFC-6455 SHA-1 accept mismatch: {hs}");
    }
}
