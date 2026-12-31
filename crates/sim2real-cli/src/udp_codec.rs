//! Zero-heap, zero-unsafe binary (184B) & stack CSV UDP packet decoders for 1 kHz RT loop.

use sim2real_core::{ControlStepInput, TactileSample};

/// Exact byte size of `#[repr(C)] ControlStepInput` (22 f64 + u8 @176 + 7B pad = 184 bytes).
pub const BINARY_UDP_PACKET_LEN: usize = core::mem::size_of::<ControlStepInput>();

#[inline]
fn rd_f64(b: &[u8], idx: usize) -> f64 {
    let o = idx * 8;
    let v = f64::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7]]);
    if v.is_finite() { v } else { 0.0 }
}

/// Zero-heap, zero-unsafe little-endian binary decoder for full `ControlStepInput` (184 bytes).
pub fn parse_udp_binary(bytes: &[u8]) -> Option<ControlStepInput> {
    if bytes.len() != BINARY_UDP_PACKET_LEN { return None; }
    Some(ControlStepInput {
        dt: rd_f64(bytes, 0), pos_t: [rd_f64(bytes, 1), rd_f64(bytes, 2)],
        vel_t: [rd_f64(bytes, 3), rd_f64(bytes, 4)], target_pos_t: [rd_f64(bytes, 5), rd_f64(bytes, 6)],
        target_vel_t: [rd_f64(bytes, 7), rd_f64(bytes, 8)], indent_n: rd_f64(bytes, 9), vel_n: rd_f64(bytes, 10),
        target_force_n: rd_f64(bytes, 11), meas_force_n: rd_f64(bytes, 12),
        meas_force_t: [rd_f64(bytes, 13), rd_f64(bytes, 14)], temperature_c: rd_f64(bytes, 15),
        tactile: TactileSample {
            c_norm: rd_f64(bytes, 16), c_shear: [rd_f64(bytes, 17), rd_f64(bytes, 18)],
            edge_ratio: rd_f64(bytes, 19), hf_energy: rd_f64(bytes, 20), lf_energy: rd_f64(bytes, 21),
        },
        contact_active: bytes[176],
    })
}

/// Zero-heap parser: prefers exact 184-byte binary ControlStepInput, falls back to stack CSV.
pub fn parse_udp_zero_heap(bytes: &[u8], dt: f64) -> ControlStepInput {
    if let Some(bin_inp) = parse_udp_binary(bytes) { return bin_inp; }
    let (mut vals, mut count) = ([0.0_f64; 12], 0usize);
    if let Ok(s) = core::str::from_utf8(bytes) {
        for part in s.trim().split(',') {
            if count >= 12 { break; }
            if let Ok(v) = part.trim().parse::<f64>() { if v.is_finite() { vals[count] = v; count += 1; } }
        }
    }
    let fn_t = if count >= 7 { vals[6] } else { 0.75 };
    let meas_fn = if count >= 8 { vals[7] } else { fn_t * 0.95 };
    ControlStepInput {
        dt, pos_t: [vals[0], vals[1]], vel_t: [vals[2], vals[3]],
        target_pos_t: [if count >= 5 { vals[4] } else { 0.003 }, if count >= 6 { vals[5] } else { 0.0 }],
        target_vel_t: [0.0, 0.0], indent_n: if count >= 9 { vals[8] } else { 0.0001 },
        vel_n: if count >= 10 { vals[9] } else { 0.0 }, target_force_n: fn_t, meas_force_n: meas_fn,
        meas_force_t: [0.1, 0.0], temperature_c: 25.0,
        tactile: TactileSample { c_norm: meas_fn, c_shear: [0.1, 0.0], edge_ratio: if count >= 11 { vals[10] } else { 0.1 }, hf_energy: 0.05, lf_energy: 1.0 },
        contact_active: if count >= 12 { u8::from(vals[11] > 0.5) } else { 1 },
    }
}
