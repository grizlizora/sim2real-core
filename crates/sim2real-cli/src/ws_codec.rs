//! Pure-Rust zero-dependency SHA-1 + Base64 for RFC-6455 WebSocket handshake & framing.

const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Compute RFC-6455 `Sec-WebSocket-Accept` = Base64(SHA-1(client_key || WS_GUID)).
pub fn ws_accept_key(client_key: &str) -> String {
    let mut input = Vec::with_capacity(client_key.len() + WS_GUID.len());
    input.extend_from_slice(client_key.trim().as_bytes());
    input.extend_from_slice(WS_GUID.as_bytes());
    base64_encode(&sha1_digest(&input))
}

pub fn sha1_digest(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476, 0xC3D2_E1F0];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 { msg.push(0); }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h[0], h[1], h[2], h[3], h[4]);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let temp = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(wi);
            e = d; d = c; c = b.rotate_left(30); b = a; a = temp;
        }
        h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c); h[3] = h[3].wrapping_add(d); h[4] = h[4].wrapping_add(e);
    }
    let mut out = [0u8; 20];
    for (i, &hi) in h.iter().enumerate() { out[4 * i..4 * i + 4].copy_from_slice(&hi.to_be_bytes()); }
    out
}

pub fn base64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64[((n >> 18) & 63) as usize] as char);
        out.push(B64[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { B64[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { B64[(n & 63) as usize] as char } else { '=' });
    }
    out
}

/// Decode a masked/unmasked RFC-6455 frame returning `(opcode, unmasked_payload)`.
pub fn decode_ws_raw(buf: &[u8]) -> Option<(u8, Vec<u8>)> {
    if buf.len() < 2 { return None; }
    let opcode = buf[0] & 0x0F;
    let masked = (buf[1] & 0x80) != 0;
    let mut len = (buf[1] & 0x7F) as usize;
    let mut pos = 2usize;
    if len == 126 {
        if buf.len() < 4 { return None; }
        len = u16::from_be_bytes([buf[2], buf[3]]) as usize;
        pos = 4;
    } else if len == 127 { return None; }
    let mask = if masked {
        if buf.len() < pos + 4 { return None; }
        let m = [buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]];
        pos += 4;
        Some(m)
    } else { None };
    if buf.len() < pos + len { return None; }
    let mut payload = buf[pos..pos + len].to_vec();
    if let Some(m) = mask {
        for (i, b) in payload.iter_mut().enumerate() { *b ^= m[i & 3]; }
    }
    Some((opcode, payload))
}

/// Decode a masked/unmasked RFC-6455 client text frame (returns payload string).
pub fn decode_ws_frame(buf: &[u8]) -> Option<String> {
    let (_, payload) = decode_ws_raw(buf)?;
    String::from_utf8(payload).ok()
}

/// Encode an unmasked server RFC-6455 frame with given first-byte FIN+opcode (`0x81` text, `0x8A` pong).
pub fn encode_ws_frame(fin_opcode: u8, b: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(b.len() + 4);
    out.push(fin_opcode);
    if b.len() < 126 { out.push(b.len() as u8); }
    else { out.push(126); out.extend_from_slice(&(b.len() as u16).to_be_bytes()); }
    out.extend_from_slice(b);
    out
}

/// Encode an unmasked server RFC-6455 text frame (opcode 0x81).
pub fn encode_ws_text(text: &str) -> Vec<u8> { encode_ws_frame(0x81, text.as_bytes()) }

/// Encode an unmasked server RFC-6455 pong frame (opcode 0x8A).
pub fn encode_ws_pong(payload: &[u8]) -> Vec<u8> { encode_ws_frame(0x8A, &payload[..payload.len().min(125)]) }
