//! Real HTTP/1.1 router (/v1/status, /v1/step, /v1/bench, /v1/telemetry) + RFC-6455 WebSocket upgrade.

use crate::ws_codec::{decode_ws_raw, encode_ws_pong, encode_ws_text, ws_accept_key};
use sim2real_core::{run_fisher_and_energy_audit, ContactState, ControlStepInput, CoreController, TactileSample};
use sim2real_oracle::{evaluate_m4_suite, CoreBlackBox};
use std::io::{Read, Write};
use std::net::TcpStream;

/// Parse simple JSON numeric key `"key": <f64>` without external dependencies.
fn extract_json_f64(body: &str, key: &str, default: f64) -> f64 {
    let pat = format!("\"{key}\"");
    if let Some(idx) = body.find(&pat) {
        if let Some(colon) = body[idx + pat.len()..].find(':') {
            let rest = body[idx + pat.len() + colon + 1..].trim_start();
            let end = rest.find([',', '}', ']', ' ', '\n', '\r']).unwrap_or(rest.len());
            match &rest[..end] {
                "false" => return 0.0, "true" => return 1.0,
                s => if let Ok(v) = s.parse::<f64>() { if v.is_finite() { return v; } }
            }
        }
    }
    default
}

pub fn parse_json_step_input(body: &str, dt: f64) -> ControlStepInput {
    let fn_t = extract_json_f64(body, "target_force_n", 0.75);
    let meas_fn = extract_json_f64(body, "meas_force_n", fn_t * 0.95);
    let edge = extract_json_f64(body, "edge_ratio", 0.12);
    ControlStepInput {
        dt: extract_json_f64(body, "dt", dt),
        pos_t: [extract_json_f64(body, "px", 0.0), extract_json_f64(body, "py", 0.0)],
        vel_t: [extract_json_f64(body, "vx", 0.0), extract_json_f64(body, "vy", 0.0)],
        target_pos_t: [extract_json_f64(body, "tx", 0.003), extract_json_f64(body, "ty", 0.0)],
        target_vel_t: [extract_json_f64(body, "tvx", 0.0), extract_json_f64(body, "tvy", 0.0)],
        indent_n: extract_json_f64(body, "indent_n", 0.0001),
        vel_n: extract_json_f64(body, "vel_n", 0.0),
        target_force_n: fn_t,
        meas_force_n: meas_fn,
        meas_force_t: [extract_json_f64(body, "meas_fx", 0.1), extract_json_f64(body, "meas_fy", 0.0)],
        temperature_c: extract_json_f64(body, "temperature_c", 25.0),
        tactile: TactileSample {
            c_norm: extract_json_f64(body, "c_norm", meas_fn),
            c_shear: [extract_json_f64(body, "c_sx", 0.1), extract_json_f64(body, "c_sy", 0.0)],
            edge_ratio: edge,
            hf_energy: extract_json_f64(body, "hf_energy", 0.05),
            lf_energy: extract_json_f64(body, "lf_energy", 1.0),
        },
        contact_active: u8::from(extract_json_f64(body, "contact_active", 1.0) > 0.5),
    }
}

fn http_reply(status: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

/// Handle one HTTP/1.1 or RFC-6455 WebSocket connection on the control server.
pub fn handle_tcp_client(stream: &mut TcpStream, ctrl: &mut CoreController, dt: f64, allow_ws: bool) {
    let mut buf = [0u8; 4096];
    let n = match stream.read(&mut buf) { Ok(n) if n > 0 => n, _ => return };
    let req = String::from_utf8_lossy(&buf[..n]);
    let mut lines = req.lines();
    let first = lines.next().unwrap_or("");
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("/");

    // Check for genuine RFC-6455 WebSocket upgrade request!
    let ws_key = req.lines().find_map(|l| {
        let lower = l.to_ascii_lowercase();
        if lower.starts_with("sec-websocket-key:") { l.split_once(':').map(|(_, v)| v.trim().to_string()) } else { None }
    });
    if allow_ws && ws_key.is_some() && (path == "/v1/stream" || path == "/ws") {
        let accept = ws_accept_key(ws_key.as_deref().unwrap_or(""));
        let hdr = format!(
            "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
        );
        if stream.write_all(hdr.as_bytes()).is_ok() {
            let mut fbuf = [0u8; 1024];
            while let Ok(m) = stream.read(&mut fbuf) {
                if m == 0 { break; }
                let Some((opcode, payload)) = decode_ws_raw(&fbuf[..m]) else { break; };
                if opcode == 0x08 { break; }
                if opcode == 0x09 { let _ = stream.write_all(&encode_ws_pong(&payload)); continue; }
                if opcode == 0x01 {
                    if let Ok(txt) = String::from_utf8(payload) {
                        let o = ctrl.step(&parse_json_step_input(&txt, dt));
                        let msg = format!("{{\"cmd_force_n\":{:.6},\"cmd_force_t\":[{:.6},{:.6}],\"chi_precursor\":{:.6},\"lex_level\":{}}}",
                            o.cmd_force_n, o.cmd_force_t[0], o.cmd_force_t[1], o.chi_precursor, o.lex_level);
                        if stream.write_all(&encode_ws_text(&msg)).is_err() { break; }
                    }
                }
            }
        }
        return;
    }

    let body = req.split_once("\r\n\r\n").or_else(|| req.split_once("\n\n")).map(|(_, b)| b).unwrap_or("");
    let resp = match (method, path) {
        ("GET", "/v1/status") => {
            let f = run_fisher_and_energy_audit();
            http_reply("200 OK", &format!(
                "{{\"status\":\"ok\",\"state_bytes\":{},\"fisher_rho_leak\":{:.3e},\"energy_err\":{:.3e}}}",
                core::mem::size_of::<ContactState>(), f.rho_leak, f.energy_balance_err
            ))
        }
        ("POST", "/v1/step") => {
            let inp = parse_json_step_input(body, dt);
            let o = ctrl.step(&inp);
            http_reply("200 OK", &format!(
                "{{\"cmd_force_n\":{:.6},\"cmd_force_t\":[{:.6},{:.6}],\"chi_precursor\":{:.6},\"yield_index\":{:.6},\"lex_level\":{},\"passivity_violation\":{:.6}}}",
                o.cmd_force_n, o.cmd_force_t[0], o.cmd_force_t[1], o.chi_precursor, o.yield_index, o.lex_level, o.passivity_violation
            ))
        }
        ("GET", "/v1/telemetry") => {
            let s = &ctrl.state;
            http_reply("200 OK", &format!(
                "{{\"mu_hat\":{:.6},\"stiff_hat\":{:.3},\"chi_precursor\":{:.6},\"alpha_hertz\":{:.6},\"tank_energy\":{:.6}}}",
                s.mu_hat, s.stiff_hat, s.chi_precursor, s.alpha_hertz, s.tank_energy
            ))
        }
        ("GET", "/v1/bench") => {
            let mut c = CoreBlackBox::with_config("Sim2Real_Core_M5", ctrl.config);
            let r = evaluate_m4_suite(&mut c, ctrl.config.scale);
            http_reply("200 OK", &format!(
                "{{\"episodes\":{},\"risk_p999\":{:.6},\"k2_stress_p999\":{:.6},\"prod_pass\":{},\"reflux_ulp\":{}}}",
                r.episodes, r.risk_p999, r.k2_stress_p999, r.prod_pass, r.max_reflux_ulp
            ))
        }
        _ => http_reply("404 Not Found", "{\"error\":\"route_not_found\"}"),
    };
    let _ = stream.write_all(resp.as_bytes());
}
