//! Mod 1: 8D Even-PGA (Spin(3,0,1) unit dual quaternions) for SE(3) & tangent transport.
//! Zero heap allocations; full 16D PGA pruned to 8D Even-PGA per M5.

/// Unit dual quaternion M = r + eps * d in Even-PGA (8 f64 scalars).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvenPga {
    pub q: [f64; 8],
}

impl EvenPga {
    pub const fn identity() -> Self {
        Self { q: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] }
    }

    /// Construct from axis-angle rotation and translation vector t [m].
    pub fn from_axis_angle_trans(axis: [f64; 3], angle: f64, t: [f64; 3]) -> Self {
        let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let (s, c) = if n > 1e-12 {
            let half = 0.5 * angle;
            (half.sin() / n, half.cos())
        } else {
            (0.0, 1.0)
        };
        let r = [c, axis[0] * s, axis[1] * s, axis[2] * s];
        let d = [
            -0.5 * (t[0] * r[1] + t[1] * r[2] + t[2] * r[3]),
            0.5 * (t[0] * r[0] + t[1] * r[3] - t[2] * r[2]),
            0.5 * (-t[0] * r[3] + t[1] * r[0] + t[2] * r[1]),
            0.5 * (t[0] * r[2] - t[1] * r[1] + t[2] * r[0]),
        ];
        Self { q: [r[0], r[1], r[2], r[3], d[0], d[1], d[2], d[3]] }.normalized()
    }

    /// Enforce unit dual quaternion constraints r.r = 1 and r.d = 0.
    pub fn normalized(self) -> Self {
        let r = [self.q[0], self.q[1], self.q[2], self.q[3]];
        let rn = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]).sqrt();
        if !rn.is_finite() || rn < 1e-15 { return Self::identity(); }
        let inv = 1.0 / rn;
        let nr = [r[0] * inv, r[1] * inv, r[2] * inv, r[3] * inv];
        let d = [self.q[4] * inv, self.q[5] * inv, self.q[6] * inv, self.q[7] * inv];
        let rd = nr[0] * d[0] + nr[1] * d[1] + nr[2] * d[2] + nr[3] * d[3];
        Self {
            q: [
                nr[0], nr[1], nr[2], nr[3],
                d[0] - rd * nr[0], d[1] - rd * nr[1], d[2] - rd * nr[2], d[3] - rd * nr[3],
            ],
        }
    }

    /// Rotate a 3D vector (force, velocity, normal) via sandwich r * v * r~.
    pub fn rotate_vec(&self, v: [f64; 3]) -> [f64; 3] {
        let (w, x, y, z) = (self.q[0], self.q[1], self.q[2], self.q[3]);
        let tx = 2.0 * (y * v[2] - z * v[1]);
        let ty = 2.0 * (z * v[0] - x * v[2]);
        let tz = 2.0 * (x * v[1] - y * v[0]);
        [
            v[0] + w * tx + (y * tz - z * ty),
            v[1] + w * ty + (z * tx - x * tz),
            v[2] + w * tz + (x * ty - y * tx),
        ]
    }

    /// Extract translation t = 2 * d * r~ in [m].
    pub fn translation(&self) -> [f64; 3] {
        let (r0, r1, r2, r3) = (self.q[0], self.q[1], self.q[2], self.q[3]);
        let (d0, d1, d2, d3) = (self.q[4], self.q[5], self.q[6], self.q[7]);
        [
            2.0 * (-d0 * r1 + d1 * r0 - d2 * r3 + d3 * r2),
            2.0 * (-d0 * r2 + d1 * r3 + d2 * r0 - d3 * r1),
            2.0 * (-d0 * r3 - d1 * r2 + d2 * r1 + d3 * r0),
        ]
    }

    /// Parallel transport rotor P_{j->i} mapping unit normal n_j onto unit normal n_i (M7 Merge).
    pub fn parallel_transport_rotor(n_from: [f64; 3], n_to: [f64; 3]) -> Self {
        let dot = (n_from[0] * n_to[0] + n_from[1] * n_to[1] + n_from[2] * n_to[2]).clamp(-1.0, 1.0);
        let cross = [
            n_from[1] * n_to[2] - n_from[2] * n_to[1],
            n_from[2] * n_to[0] - n_from[0] * n_to[2],
            n_from[0] * n_to[1] - n_from[1] * n_to[0],
        ];
        if dot < -0.9999 {
            let orth = if n_from[0].abs() < 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let ax = [
                n_from[1] * orth[2] - n_from[2] * orth[1],
                n_from[2] * orth[0] - n_from[0] * orth[2],
                n_from[0] * orth[1] - n_from[1] * orth[0],
            ];
            return Self::from_axis_angle_trans(ax, core::f64::consts::PI, [0.0; 3]);
        }
        Self { q: [1.0 + dot, cross[0], cross[1], cross[2], 0.0, 0.0, 0.0, 0.0] }.normalized()
    }

    /// Integrate incremental contact displacement in dimensionless tangent frame.
    pub fn integrate_displacement(q_in: [f64; 8], dp_t: [f64; 2], d_gap: f64) -> [f64; 8] {
        let cur = Self { q: q_in }.normalized();
        let t = cur.translation();
        let next_t = [t[0] + dp_t[0], t[1] + dp_t[1], t[2] + d_gap];
        let (r0, r1, r2, r3) = (cur.q[0], cur.q[1], cur.q[2], cur.q[3]);
        let d = [
            -0.5 * (next_t[0] * r1 + next_t[1] * r2 + next_t[2] * r3),
            0.5 * (next_t[0] * r0 + next_t[1] * r3 - next_t[2] * r2),
            0.5 * (-next_t[0] * r3 + next_t[1] * r0 + next_t[2] * r1),
            0.5 * (next_t[0] * r2 - next_t[1] * r1 + next_t[2] * r0),
        ];
        Self { q: [r0, r1, r2, r3, d[0], d[1], d[2], d[3]] }.normalized().q
    }
}
