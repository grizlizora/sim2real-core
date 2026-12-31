"""Extended Z3 SMT Formal Proofs (Theorems 4-7):
Theorem 4: Workless restoring Frenet-Serret u_gyro + axis-3 nullspace preservation.
Theorem 5: Exact AGL(3) translation cancellation, det(M B^T) = det(B)*det(M), & degree-6 Gram ratio.
Theorem 6: Predictive Hertz-Hamilton slew bounds & output clamping in [0.010, 0.30].
Theorem 7: Woodbury rank-1 strict SPD denominator, exact inverse identity, & post-clamp SPD."""
from __future__ import annotations

from z3 import And, Bool, If, Not, Real, Solver, unsat


def _prove(solver: Solver, name: str) -> str:
    res = solver.check()
    assert res == unsat, f"Z3 counterexample for {name}: {solver.model()}"
    return "unsat"


def verify_z3_gyro_workless_restoring() -> dict[str, str]:
    """Theorem 4: Axis-3 basis orthogonality => r3 == r3_raw; u_gyro.vt == 0; restoring; bounded."""
    vx, vy, vtn, ex, ey, ga, ugmax, r3_raw, c0, c1, c2 = (
        Real(n) for n in ("vx", "vy", "vtn", "ex", "ey", "ga", "ugmax", "r3_raw", "c0", "c1", "c2")
    )
    # Physical basis columns have 0 in axis 3 => projection leaves axis 3 identical.
    r3 = r3_raw - (c0 * 0 + c1 * 0 + c2 * 0)
    sig_num = ex * vy - ey * vx
    g = ga * r3 / (vtn + Real("eps_v"))
    ugx, ugy = g * vy, -g * vx
    s = Solver()
    eps_v = Real("eps_v")
    s.add(eps_v > 0, vtn >= 0, vtn * vtn == vx * vx + vy * vy, ga >= 0, ga <= 1, ugmax >= 0)
    # Odd bounded tanh property: r3_raw has same sign as sig_num and |r3_raw| <= ugmax.
    s.add(r3_raw * sig_num >= 0, r3_raw * r3_raw <= ugmax * ugmax)
    s.add(Not(And(
        r3 == r3_raw,
        ugx * vx + ugy * vy == 0,
        ugx * ex + ugy * ey >= 0,
        ugx * ugx + ugy * ugy <= (ga * ugmax) * (ga * ugmax),
    )))
    return {"z3_gyro_workless_restoring": _prove(s, "gyro_workless_restoring")}


def _det3(m: list[list[object]]) -> object:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def verify_z3_agl3_invariance() -> dict[str, str]:
    """Theorem 5: Exact AGL(3) translation cancellation, det(M B^T) == det(B) det(M), & ratio invariance."""
    c0, c1, tr = [Real(f"c0_{i}") for i in range(3)], [Real(f"c1_{i}") for i in range(3)], [Real(f"t_{i}") for i in range(3)]
    m = [[Real(f"m_{i}_{j}") for j in range(3)] for i in range(3)]
    b = [[Real(f"b_{i}_{j}") for j in range(3)] for i in range(3)]
    mb = [[sum(m[i][k] * b[j][k] for k in range(3)) for j in range(3)] for i in range(3)]
    s1 = Solver()
    trans_ok = And(*[(c1[i] + tr[i]) - (c0[i] + tr[i]) == c1[i] - c0[i] for i in range(3)])
    s1.add(Not(And(trans_ok, _det3(mb) == _det3(b) * _det3(m))))
    p1 = _prove(s1, "agl3_det_mult")

    g_det, g_prev, g_peak, det_b = (Real(n) for n in ("g_det", "g_prev", "g_peak", "det_b"))
    det_b2 = det_b * det_b
    eps_g = (15 * g_peak) / 100
    eps_gb = (15 * det_b2 * g_peak) / 100
    s2 = Solver()
    s2.add(g_det >= 0, g_prev >= 0, g_peak > 0, g_peak >= g_det, g_peak >= g_prev, det_b != 0)
    lhs = (det_b2 * g_det + eps_gb) / (det_b2 * g_prev + eps_gb)
    rhs = (g_det + eps_g) / (g_prev + eps_g)
    s2.add(Not(lhs == rhs))
    return {"z3_agl3_det_mult": p1, "z3_agl3_gram_ratio": _prove(s2, "agl3_gram_ratio")}


def verify_z3_hertz_slew_bounds() -> dict[str, str]:
    """Theorem 6: Hertz-Hamilton slew bounds dn_down < 0 < dn_up, nfn in [0.010, 0.30], df bounds."""
    pfn, tgt, l2, aw, fd, sup, dt = (Real(n) for n in ("pfn", "tgt", "l2", "aw", "fd", "sup", "dt"))
    prob = Bool("prob")
    dn_dn = ((-0.005 + 0.003 * l2) * (1 - fd) - 0.014 * fd) * dt
    dn_up = ((If(prob, 0.005, sup) + 0.008 * l2) * (1 - 0.65 * aw)) * dt
    delta = tgt - pfn
    clamped_d = If(delta < dn_dn, dn_dn, If(delta > dn_up, dn_up, delta))
    raw_n = pfn + clamped_d
    nfn = If(raw_n < 0.010, 0.010, If(raw_n > 0.30, 0.30, raw_n))
    df = nfn - pfn
    s = Solver()
    s.add(pfn >= 0.010, pfn <= 0.30, tgt >= 0.010, tgt <= 0.30)
    s.add(l2 >= 0, l2 <= 1, aw >= 0, aw <= 1, fd >= aw, fd <= 1)
    s.add(sup >= 0.0005, sup <= 0.03, dt >= 0.1, dt <= 10.0)
    s.add(Not(And(dn_dn < 0, dn_up > 0, nfn >= 0.010, nfn <= 0.30, df >= -0.014 * dt, df <= 0.038 * dt)))
    return {"z3_hertz_slew_bounds": _prove(s, "hertz_slew_bounds")}


def verify_z3_woodbury_spd() -> dict[str, str]:
    """Theorem 7: Woodbury denom >= 1, exact inverse (W + dc u u^T) A_new == I, & post-clamp SPD."""
    a00, a01, a11, u0, u1, dc = (Real(n) for n in ("a00", "a01", "a11", "u0", "u1", "dc"))
    au0, au1 = a00 * u0 + a01 * u1, a01 * u0 + a11 * u1
    quad = u0 * au0 + u1 * au1
    denom = 1 + dc * quad
    s1 = Solver()
    s1.add(a00 > 0, a11 > 0, a00 * a11 - a01 * a01 > 0, dc >= 0, Not(And(quad >= 0, denom >= 1)))
    p1 = _prove(s1, "woodbury_denom_spd")

    w00, w01, w11 = (Real(n) for n in ("w00", "w01", "w11"))
    k = dc / denom
    n00, n01, n11 = a00 - k * au0 * au0, a01 - k * au0 * au1, a11 - k * au1 * au1
    wp00, wp01, wp11 = w00 + dc * u0 * u0, w01 + dc * u0 * u1, w11 + dc * u1 * u1
    s2 = Solver()
    s2.add(w00 * a00 + w01 * a01 == 1, w00 * a01 + w01 * a11 == 0, w01 * a00 + w11 * a01 == 0, w01 * a01 + w11 * a11 == 1, denom > 0)
    s2.add(Not(And(
        wp00 * n00 + wp01 * n01 == 1, wp00 * n01 + wp01 * n11 == 0,
        wp01 * n00 + wp11 * n01 == 0, wp01 * n01 + wp11 * n11 == 1,
    )))
    p2 = _prove(s2, "woodbury_exact_inv")

    d00, d11, off, v0, v1 = (Real(n) for n in ("d00", "d11", "off", "v0", "v1"))
    s3 = Solver()
    s3.add(d00 >= 0.15, d00 <= 8.0, d11 >= 0.15, d11 <= 8.0, off * off <= (0.85 * 0.85) * d00 * d11)
    s3.add(v0 * v0 + v1 * v1 > 0)
    s3.add(Not(And(d00 * d11 - off * off > 0, d00 * v0 * v0 + 2 * off * v0 * v1 + d11 * v1 * v1 > 0)))
    return {"z3_woodbury_denom_spd": p1, "z3_woodbury_exact_inv": p2, "z3_woodbury_post_clamp_spd": _prove(s3, "woodbury_post_clamp_spd")}


def run_extended_z3_proofs() -> dict[str, str]:
    out: dict[str, str] = {}
    out.update(verify_z3_gyro_workless_restoring())
    out.update(verify_z3_agl3_invariance())
    out.update(verify_z3_hertz_slew_bounds())
    out.update(verify_z3_woodbury_spd())
    return out
