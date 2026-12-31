//! Fail-closed JSON parameter profile loader with canonical SHA-256 & physical bounds verification.

use crate::sha256::sha256_hex;
use sim2real_core::{CalibratedParams, CoreConfig};
use std::fs;
use std::path::Path;

const PARAM_KEYS: [&str; 22] = [
    "cusum_decay", "cusum_k", "damping_zeta", "ff_base_gain", "ff_l2_atten", "ft_cone_scale",
    "k_hertz", "ki_base", "l2_fn_boost", "l2_kd_brake", "m2_indent_gate", "mu_base_gain",
    "mu_m3_gain", "mu_pe_vref_scale", "mu_prior", "omega_m3_boost", "omega_n_nd", "oust_gain_t",
    "oustaloup_alpha", "p_frag_mid", "rsf_a_direct", "slew_dn_up",
];

/// Canonical deterministic ASCII payload for SHA-256 signing of `CalibratedParams` (matches Python).
#[inline(never)]
pub fn canonical_params_payload(p: &CalibratedParams) -> String {
    let pairs = p.as_named_pairs();
    let mut out = String::with_capacity(512);
    for (idx, (k, v)) in pairs.iter().enumerate() {
        if idx > 0 { out.push(';'); }
        use core::fmt::Write;
        let _ = write!(&mut out, "{k}={v:.9}");
    }
    out
}

/// Compute lowercase hex SHA-256 over the canonical 22-parameter string.
pub fn canonical_params_sha256(p: &CalibratedParams) -> String {
    sha256_hex(canonical_params_payload(p).as_bytes())
}

#[inline(never)]
fn extract_json_str(raw: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let (_, after) = raw.split_once(&pat)?;
    let rest = after.trim_start().strip_prefix(':')?.trim_start().strip_prefix('"')?;
    let (val, _) = rest.split_once('"')?;
    Some(val.to_string())
}

#[inline(never)]
fn extract_params_block(raw: &str) -> Option<&str> {
    let (_, after) = raw.split_once("\"params\"")?;
    let (_, after_open) = after.trim_start().strip_prefix(':')?.split_once('{')?;
    let (inside, _) = after_open.split_once('}')?;
    Some(inside)
}

#[inline(never)]
fn params_from_array(v: &[f64; 22]) -> CalibratedParams {
    CalibratedParams {
        cusum_decay: v[0], cusum_k: v[1], damping_zeta: v[2], ff_base_gain: v[3],
        ff_l2_atten: v[4], ft_cone_scale: v[5], k_hertz: v[6], ki_base: v[7],
        l2_fn_boost: v[8], l2_kd_brake: v[9], m2_indent_gate: v[10], mu_base_gain: v[11],
        mu_m3_gain: v[12], mu_pe_vref_scale: v[13], mu_prior: v[14], omega_m3_boost: v[15],
        omega_n_nd: v[16], oust_gain_t: v[17], oustaloup_alpha: v[18], p_frag_mid: v[19],
        rsf_a_direct: v[20], slew_dn_up: v[21],
    }
}

/// Parse & strictly verify `CalibratedParams` JSON (SHA-256 digest + `validate_bounds()` fail-closed).
#[inline(never)]
pub fn parse_and_verify_params_json(raw: &str) -> Result<CoreConfig, String> {
    let expected = extract_json_str(raw, "params_sha256")
        .ok_or_else(|| "Missing required 'params_sha256' string in params JSON".to_string())?;
    let block = extract_params_block(raw)
        .ok_or_else(|| "Missing required 'params' object in params JSON".to_string())?;
    let mut vals = [0.0_f64; 22];
    let mut seen = [false; 22];
    for item in block.split(',') {
        let t = item.trim();
        if t.is_empty() { continue; }
        let (k_raw, v_raw) = t.split_once(':').ok_or_else(|| format!("Malformed entry '{t}'"))?;
        let key = k_raw.trim().trim_matches('"');
        let idx = PARAM_KEYS.iter().position(|&k| k == key)
            .ok_or_else(|| format!("Unknown parameter key '{key}'"))?;
        let val: f64 = v_raw.trim().parse().map_err(|_| format!("Invalid float for '{key}'"))?;
        if !val.is_finite() { return Err(format!("Non-finite value for param '{key}'")); }
        vals[idx] = val;
        seen[idx] = true;
    }
    if !seen.iter().all(|&b| b) {
        return Err("Expected all 22 parameters in 'params' object".to_string());
    }
    let p = params_from_array(&vals);
    let got = canonical_params_sha256(&p);
    if !got.eq_ignore_ascii_case(expected.trim()) {
        return Err(format!("params_sha256 mismatch: expected {expected}, computed {got}"));
    }
    CoreConfig::with_params(p)
        .ok_or_else(|| "CalibratedParams failed fail-closed physical validate_bounds()".to_string())
}

/// Load & verify a JSON parameter profile file from disk.
pub fn load_params_file(path: &Path) -> Result<CoreConfig, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("Failed reading '{}': {e}", path.display()))?;
    parse_and_verify_params_json(&raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params_json_sha256_accepts_valid_and_rejects_tampered() {
        let p = CalibratedParams::nominal();
        let digest = canonical_params_sha256(&p);
        let mut body = String::from("{\"params\": {");
        for (i, (k, v)) in p.as_named_pairs().iter().enumerate() {
            if i > 0 { body.push_str(", "); }
            use core::fmt::Write;
            let _ = write!(&mut body, "\"{k}\": {v}");
        }
        let good = format!("{body}}}, \"params_sha256\": \"{digest}\"}}");
        let bad = format!("{body}}}, \"params_sha256\": \"{}\"}}", "0".repeat(64));
        assert!(parse_and_verify_params_json(&good).is_ok());
        assert!(parse_and_verify_params_json(&bad).is_err());
    }
}
