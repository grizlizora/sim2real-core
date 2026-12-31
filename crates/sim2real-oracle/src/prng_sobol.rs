//! Deterministic counter-based PRNG, Student-t_nu noise, and 6D Sobol QMC (U7, M4).

use core::f64::consts::TAU;

/// Deterministic bijective SplitMix64 counter-based PRNG (zero OS entropy).
#[derive(Debug, Clone, Copy)]
pub struct CounterPrng {
    state: u64,
}

impl CounterPrng {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed ^ 0x9E37_79B9_7F4A_7C15 }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in (0, 1).
    pub fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Standard Gaussian N(0, 1) via Box-Muller.
    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }

    /// Heavy-tailed Student-t_nu noise (nu = 3 by default for M4 outlier stress).
    pub fn next_student_t(&mut self, nu: usize) -> f64 {
        let z = self.next_normal();
        let mut chi2 = 0.0;
        let dof = nu.max(2);
        for _ in 0..dof {
            let g = self.next_normal();
            chi2 += g * g;
        }
        let val = z / (chi2 / (dof as f64)).sqrt().max(1e-9);
        val.clamp(-12.0, 12.0)
    }
}

/// 6-dimensional Sobol quasi-Monte-Carlo generator (Gray-code, Joe & Kuo direction numbers).
#[derive(Debug, Clone)]
pub struct Sobol6D {
    dirs: [[u32; 32]; 6],
    x: [u32; 6],
    index: u32,
}

impl Sobol6D {
    pub fn new() -> Self {
        // Primitive polynomials (degree, poly_a, initial m_i) for dims 1..6.
        const DEGS: [usize; 5] = [1, 2, 3, 3, 4];
        const POLYS: [u32; 5] = [0, 1, 1, 2, 1];
        const M_INIT: [[u32; 4]; 5] = [
            [1, 0, 0, 0],
            [1, 3, 0, 0],
            [1, 3, 1, 0],
            [1, 1, 1, 0],
            [1, 1, 3, 3],
        ];
        let mut dirs = [[0u32; 32]; 6];
        for (i, slot) in dirs[0].iter_mut().enumerate() {
            *slot = 1u32 << (31 - i);
        }
        for d in 0..5 {
            let s = DEGS[d];
            let a = POLYS[d];
            let mut m = [0u32; 32];
            m[..s].copy_from_slice(&M_INIT[d][..s]);
            for i in s..32 {
                let mut v = m[i - s] ^ (m[i - s] << s);
                for k in 1..s {
                    if ((a >> (s - 1 - k)) & 1) != 0 {
                        v ^= m[i - k] << k;
                    }
                }
                m[i] = v;
            }
            for i in 0..32 {
                dirs[d + 1][i] = m[i] << (31 - i);
            }
        }
        Self { dirs, x: [0; 6], index: 0 }
    }

    /// Return next 6D low-discrepancy point in (0, 1)^6.
    pub fn next_point(&mut self) -> [f64; 6] {
        self.index = self.index.wrapping_add(1);
        let c = self.index.trailing_zeros().min(31) as usize;
        let mut out = [0.0; 6];
        let norm = 1.0 / ((1u64 << 32) as f64);
        for (d, slot) in out.iter_mut().enumerate() {
            self.x[d] ^= self.dirs[d][c];
            *slot = (self.x[d] as f64) * norm;
        }
        out
    }
}

impl Default for Sobol6D {
    fn default() -> Self {
        Self::new()
    }
}
