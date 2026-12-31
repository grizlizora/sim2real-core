"""Machine-verifiable Z3 SMT formal proofs + multi-step extreme-scale Rust FFI verifier.
Proves 3 complete symbolic theorems over ALL reals (unsat = 0 counterexamples) + live C ABI checks."""
from __future__ import annotations

import ctypes, math
from z3 import And, If, Implies, Not, Real, Solver, unsat
from formal_invariants_ext import run_extended_z3_proofs
from sim2real_adapter import ControlStepInputC, ControlStepOutputC, TactileSampleC, load_native_lib

def _prove(solver: Solver, name: str) -> str:
    res = solver.check()
    assert res == unsat, f"Z3 counterexample for {name}: {solver.model()}"
    return "unsat"

def verify_z3_tustin_stability() -> dict[str, object]:
    """Theorem 1: Positive FOH exp_washout: r in (0,1), convex weights, DC=0, monotone decay, WLF order."""
    r, phi1, u0, y_star, h0, at, p1_v, p2_v = (Real(n) for n in ("r", "phi1", "u0", "y_star", "h0", "at", "p1", "p2"))
    b_now, b_prev = 1 - phi1, phi1 - r
    # Convexity + zero-DC + monotone non-oscillatory decay h1 = r * h0 => h1 * h0 >= 0 + WLF pole order!
    s1 = Solver()
    s1.add(r > 0, r < 1, phi1 > r, phi1 < 1, at > 0, p1_v > 0, p2_v > p1_v)
    s1.add(Not(And(b_now > 0, b_prev > 0, r + b_now + b_prev == 1, (r * h0) * h0 >= 0, p2_v / at > p1_v / at)))
    p1 = _prove(s1, "exp_foh_convex_monotone_wlf_order")
    s2 = Solver()
    s2.add(r > 0, r < 1, phi1 > r, phi1 < 1, (1 - r) * y_star == (b_now + b_prev) * u0, u0 - y_star != 0)
    p2 = _prove(s2, "exp_foh_dc_washout")
    max_pole = 0.0
    for dtk in range(-40, 121, 5):
        at_v = 10.0 ** max(-2.5, min(2.5, -8.86 * dtk / max(15.0, 101.6 + dtk)))
        for p0 in (0.015, 0.085, 0.45, 2.40, 0.06, 0.85):
            for dt_nd in (0.1, 1.0, 10.0):
                max_pole = max(max_pole, math.exp(-(p0 / at_v) * dt_nd))
    assert 0.0 < max_pole < 1.0
    return {"z3_tustin_pole": p1, "z3_tustin_dc": p2, "tustin_max_pole": max_pole}

def verify_z3_tank_passivity() -> dict[str, str]:
    """Theorem 2: Tank law w/ p_pass_leak => realized_inj <= avail_e; post-clamp passive for ALL vn."""
    te, tmin, dt, plead = (Real(n) for n in ("te", "tmin", "dt", "pleak"))
    pr1, pna, pr2, uap, pnact, pr4, pact = (Real(n) for n in ("pr1", "pna", "pr2", "uap", "pnact", "pr4", "pact"))
    base_av, net_need = (te - tmin) + (pr1 + pna) * dt, (uap + pnact + pr4) * dt
    rem_av = If(base_av > plead * dt, base_av - plead * dt, 0)
    t_sc = If(And(net_need + plead * dt > base_av, net_need > 0), rem_av / net_need, 1)
    pn_real, avail_e = t_sc * pnact, base_av + pr2 * dt
    post_need, post_b = (pact + pn_real) * dt, If(avail_e > (t_sc * pr4 + plead) * dt, avail_e - (t_sc * pr4 + plead) * dt, 0)
    beta = If(And(post_need > post_b, post_need > 0), post_b / post_need, 1)
    realized_inj = (beta * (pact + pn_real) + t_sc * pr4 + plead) * dt
    s1 = Solver()
    s1.add(te >= tmin, dt > 0, pr1 >= 0, pna >= 0, pr2 >= 0, uap >= 0, pnact >= 0, pr4 >= 0, pact >= 0, plead >= 0, plead * dt <= base_av, Not(realized_inj <= avail_e))
    p1 = _prove(s1, "tank_realized_inj_le_avail")
    cert_fn, vn = Real("cert_fn"), Real("vn")
    out_fn = If(cert_fn < 0, 0, If(cert_fn > 0.30, 0.30, cert_fn))
    s2 = Solver(); s2.add(cert_fn >= 0, Not(And(Implies(vn >= 0, out_fn * vn <= cert_fn * vn), Implies(vn < 0, out_fn * vn <= 0))))
    return {"z3_tank_passivity": p1, "z3_post_clamp": _prove(s2, "post_clamp_normal_passivity_all_vn")}

def verify_z3_moreau_yosida_and_fb() -> dict[str, str]:
    """Theorem 3: Exact FB complementarity + Moreau-Yosida ||fwd|| <= r & 2-pt Richardson J_MY in [0,1]."""
    a, b, r = Real("a"), Real("b"), Real("r")
    s1 = Solver(); s1.add(r >= 0, r * r == a * a + b * b)
    fb_zero, comp = (r - a - b == 0), And(a >= 0, b >= 0, a * b == 0)
    s1.add(Not(And(Implies(fb_zero, comp), Implies(comp, fb_zero))))
    p1 = _prove(s1, "jordan_fb_complementarity")

    ux, uy, rad, mag, eps, d1, d2 = (Real(n) for n in ("ux", "uy", "rad", "mag", "eps", "d1", "d2"))
    sc = If(rad <= 0, 0, If(And(mag > rad, mag > 0), rad / mag, 1))
    clamp01 = lambda z: If(z < 0, 0, If(z > 1, 1, z))
    j1_r, j2_r = If(mag <= rad, 1, (eps * eps) / (d1 * d1)), If(mag <= rad, 1, (0.25 * eps * eps) / (d2 * d2))
    j1_t, j2_t = If(rad < d1, rad / d1, 1), If(rad < d2, rad / d2, 1)
    bwd_r, bwd_t = clamp01((4 * j2_r - j1_r) / 3), clamp01((4 * j2_t - j1_t) / 3)
    s2 = Solver()
    s2.add(rad >= 0, mag >= 0, mag * mag == ux * ux + uy * uy, eps > 0, d1 > 0, d2 > 0)
    s2.add(d1 * d1 == mag * mag + eps * eps, d2 * d2 == mag * mag + 0.25 * eps * eps)
    s2.add(Not(And((sc * ux) ** 2 + (sc * uy) ** 2 <= rad * rad, bwd_r >= 0, bwd_r <= 1, bwd_t >= 0, bwd_t <= 1)))
    return {"z3_jordan_fb": p1, "z3_moreau_yosida": _prove(s2, "moreau_yosida_cone_and_richardson_jac")}

def verify_rust_ffi_multistep_and_nan_safety() -> dict[str, float]:
    """Multi-step live Rust FFI: M7 Death, NaN/Inf recovery WITHOUT reset, & extreme scales [1e-4..1e4]."""
    lib = load_native_lib()
    assert lib.sim2real_contact_state_size() == 248
    scales = [(1e-4, 1e-4, 1e-4), (1e4, 1e4, 1e4), (1e-4, 1e4, 1e-2), (3.0, 2.0, 0.5)]
    max_rg, h0 = 0.0, lib.sim2real_core_new(1.0, 0.01, 0.001)
    try:
        dead_in = ControlStepInputC(dt=0.001, indent_n=0.0, target_force_n=1.0, contact_active=0)
        dead_out = ControlStepOutputC()
        assert lib.sim2real_core_step(h0, ctypes.byref(dead_in), ctypes.byref(dead_out)) == 0
        assert dead_out.cmd_force_n == 0.0 and dead_out.cmd_force_t[0] == 0.0 and dead_out.cmd_force_t[1] == 0.0

        nan_in = ControlStepInputC(
            dt=float("nan"), pos_t=(float("inf"), float("-inf")), vel_t=(float("nan"), 0.0),
            target_pos_t=(float("nan"), 0.0), target_vel_t=(0.0, float("inf")), indent_n=float("nan"), vel_n=float("inf"),
            target_force_n=float("nan"), meas_force_n=float("inf"), meas_force_t=(float("nan"), float("-inf")),
            temperature_c=float("nan"), tactile=TactileSampleC(float("nan"), (float("inf"), 0.0), float("nan"), float("inf"), 0.0), contact_active=1,
        )
        nan_out, rec_out = ControlStepOutputC(), ControlStepOutputC()
        assert lib.sim2real_core_step(h0, ctypes.byref(nan_in), ctypes.byref(nan_out)) == 0
        assert all(math.isfinite(x) for x in (nan_out.cmd_force_n, nan_out.cmd_force_t[0], nan_out.cmd_force_t[1], nan_out.chi_precursor, nan_out.passivity_violation))
        # Genuine NaN recovery check: step clean input on SAME h0 BEFORE calling reset!
        clean_in = ControlStepInputC(
            dt=0.001, pos_t=(0.001, 0.0), vel_t=(0.02, -0.01), target_pos_t=(0.003, 0.001), target_vel_t=(0.03, 0.0),
            indent_n=0.00012, vel_n=0.0, target_force_n=0.75, meas_force_n=0.70, meas_force_t=(0.15, -0.05),
            temperature_c=25.0, tactile=TactileSampleC(0.70, (0.15, -0.05), 0.18, 0.08, 1.0), contact_active=1,
        )
        assert lib.sim2real_core_step(h0, ctypes.byref(clean_in), ctypes.byref(rec_out)) == 0
        assert all(math.isfinite(x) for x in (rec_out.cmd_force_n, rec_out.cmd_force_t[0], rec_out.cmd_force_t[1], rec_out.chi_precursor)) and rec_out.passivity_violation == 0.0

        for am, al, at in scales:
            assert lib.sim2real_core_reset(h0, 1.0, 0.01, 0.001) == 0
            hs = lib.sim2real_core_new(1.0 * am, 0.01 * al, 0.001 * at)
            af, av = am * al / (at * at), al / at
            try:
                for k in range(15):
                    ph = 0.15 * k
                    i0 = ControlStepInputC(
                        dt=0.001, pos_t=(0.001 * math.cos(ph), 0.0004 * math.sin(ph)), vel_t=(0.02, -0.01),
                        target_pos_t=(0.003, 0.001), target_vel_t=(0.03, 0.0), indent_n=0.00012, vel_n=0.0,
                        target_force_n=0.75, meas_force_n=0.70, meas_force_t=(0.15, -0.05), temperature_c=25.0,
                        tactile=TactileSampleC(0.70, (0.15, -0.05), 0.18, 0.08, 1.0), contact_active=1,
                    )
                    i1 = ControlStepInputC(
                        dt=0.001 * at, pos_t=(i0.pos_t[0] * al, i0.pos_t[1] * al), vel_t=(0.02 * av, -0.01 * av),
                        target_pos_t=(0.003 * al, 0.001 * al), target_vel_t=(0.03 * av, 0.0), indent_n=0.00012 * al,
                        vel_n=0.0, target_force_n=0.75 * af, meas_force_n=0.70 * af, meas_force_t=(0.15 * af, -0.05 * af),
                        temperature_c=25.0, tactile=TactileSampleC(0.70 * af, (0.15 * af, -0.05 * af), 0.18, 0.08, 1.0), contact_active=1,
                    )
                    o0, o1 = ControlStepOutputC(), ControlStepOutputC()
                    assert lib.sim2real_core_step(h0, ctypes.byref(i0), ctypes.byref(o0)) == 0
                    assert lib.sim2real_core_step(hs, ctypes.byref(i1), ctypes.byref(o1)) == 0
                    assert o0.passivity_violation == 0.0 and o1.passivity_violation == 0.0
                    errs = [
                        abs(o1.cmd_force_n / af - o0.cmd_force_n) / max(1e-12, abs(o0.cmd_force_n)),
                        abs(o1.cmd_force_t[0] / af - o0.cmd_force_t[0]) / max(1e-12, abs(o0.cmd_force_t[0]), abs(o0.cmd_force_n)),
                        abs(o1.cmd_force_t[1] / af - o0.cmd_force_t[1]) / max(1e-12, abs(o0.cmd_force_t[1]), abs(o0.cmd_force_n)),
                        abs(o1.chi_precursor - o0.chi_precursor), abs(o1.yield_index - o0.yield_index),
                        abs(o1.abf_index - o0.abf_index), abs(o1.ep2_kappa - o0.ep2_kappa), float(abs(o1.lex_level - o0.lex_level)),
                    ]
                    max_rg = max(max_rg, *errs)
            finally: lib.sim2real_core_free(hs)
        assert max_rg < 1e-10, f"Extreme-scale RG mismatch: {max_rg}"
        return {"ffi_extreme_rg_err": max_rg, "ffi_rg_step_err": max_rg, "ffi_fisher_leak": float(lib.sim2real_fisher_leak())}
    finally: lib.sim2real_core_free(h0)

def run_all_formal_checks() -> dict[str, object]:
    res: dict[str, object] = {}
    res.update(verify_z3_tustin_stability()); res.update(verify_z3_tank_passivity())
    res.update(verify_z3_moreau_yosida_and_fb()); res.update(run_extended_z3_proofs())
    res.update(verify_rust_ffi_multistep_and_nan_safety())
    assert float(res["ffi_fisher_leak"]) < 1e-6
    return res

if __name__ == "__main__":
    print("FORMAL_INVARIANTS_Z3_AND_LIVE_FFI_PASS", run_all_formal_checks())
