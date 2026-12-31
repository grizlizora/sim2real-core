"""End-to-end Python bridge verification covering BOTH ctypes_ffi & PyO3 dispatch paths."""
from __future__ import annotations

import importlib.machinery, importlib.util, os, platform, sys
from pathlib import Path
from formal_invariants import run_all_formal_checks
from sim2real_adapter import ControlStepInputC, Sim2RealGymAdapter, TactileSampleC, load_native_lib


def _try_load_built_pyo3_cdylib() -> bool:
    """Load compiled Rust sim2real-py cdylib honoring CARGO_TARGET_DIR."""
    root = Path(__file__).resolve().parent.parent
    target_dir = Path(os.environ["CARGO_TARGET_DIR"]) if "CARGO_TARGET_DIR" in os.environ else (root / "target")
    lib_name = {"Darwin": "libsim2real_core_py.dylib", "Windows": "sim2real_core_py.dll"}.get(
        platform.system(), "libsim2real_core_py.so"
    )
    for prof in ("release", "debug"):
        cand = target_dir / prof / lib_name
        if cand.exists():
            loader = importlib.machinery.ExtensionFileLoader("sim2real_core", str(cand))
            spec = importlib.util.spec_from_loader("sim2real_core", loader)
            if spec is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            loader.exec_module(mod)
            sys.modules["sim2real_core"] = mod
            return True
    return False


def main() -> None:
    formal = run_all_formal_checks()
    z3_keys = (
        "z3_tustin_pole", "z3_tustin_dc", "z3_tank_passivity", "z3_post_clamp",
        "z3_jordan_fb", "z3_moreau_yosida", "z3_gyro_workless_restoring",
        "z3_agl3_det_mult", "z3_agl3_gram_ratio", "z3_hertz_slew_bounds",
        "z3_woodbury_denom_spd", "z3_woodbury_exact_inv", "z3_woodbury_post_clamp_spd",
    )
    assert all(formal[k] == "unsat" for k in z3_keys), f"Missing/failed Z3 proof: {formal}"
    assert formal["ffi_rg_step_err"] < 1e-12 and formal["ffi_fisher_leak"] < 1e-6 and formal["tustin_max_pole"] < 1.0

    inp = ControlStepInputC(
        dt=0.001, pos_t=(0.0, 0.0), vel_t=(0.0, 0.0), target_pos_t=(0.003, 0.001),
        target_vel_t=(0.01, 0.0), indent_n=0.0001, vel_n=0.0, target_force_n=0.75,
        meas_force_n=0.70, meas_force_t=(0.1, 0.0), temperature_c=25.0,
        tactile=TactileSampleC(0.70, (0.1, 0.0), 0.12, 0.06, 1.0), contact_active=1,
    )
    assert _try_load_built_pyo3_cdylib(), "Live PyO3 cdylib was not built/tested!"
    mod = sys.modules["sim2real_core"]

    # 1) Full 10-field parity + state_snapshot + step_fast + reset + set_ablations across BOTH backends:
    ffi_ad, py_ad = Sim2RealGymAdapter(backend="ctypes_ffi"), Sim2RealGymAdapter(backend="pyo3")
    o_ffi, o_py = ffi_ad.step(inp), py_ad.step(inp)
    d_ffi, d_py = ffi_ad.step_dict(inp), py_ad.step_dict(inp)
    for k in ("cmd_force_n", "chi_precursor", "yield_index", "abf_index", "ep2_kappa", "passivity_violation"):
        assert abs(getattr(o_py, k) - getattr(o_ffi, k)) < 1e-12, f"step() mismatch on {k}"
        assert abs(float(d_py[k]) - float(d_ffi[k])) < 1e-12, f"step_dict() mismatch on {k}"
    for i in range(2):
        assert abs(o_py.cmd_force_t[i] - o_ffi.cmd_force_t[i]) < 1e-12
        assert abs(o_py.wrench.diss_t[i] - o_ffi.wrench.diss_t[i]) < 1e-12
        assert abs(o_py.wrench.mem_t[i] - o_ffi.wrench.mem_t[i]) < 1e-12
    assert abs(o_py.wrench.cons_n - o_ffi.wrench.cons_n) < 1e-12 and abs(o_py.wrench.mem_n - o_ffi.wrench.mem_n) < 1e-12
    assert all(abs(o_py.wrench.res_perp[i] - o_ffi.wrench.res_perp[i]) < 1e-12 for i in range(4))
    assert o_py.lex_level == o_ffi.lex_level and o_py.probing_active == o_ffi.probing_active

    s_ffi, s_py = ffi_ad.state_snapshot(), py_ad.state_snapshot()
    assert set(s_ffi.keys()) == set(s_py.keys()) and len(s_ffi) == 7
    for k in s_ffi:
        assert abs(s_ffi[k] - s_py[k]) < 1e-12, f"state_snapshot mismatch on {k}"

    # 2) Verify reset(), step_fast(), and AblationFlags / set_ablations() parity:
    ffi_ad.reset(); py_ad.reset()
    f_ffi, f_py = ffi_ad.step_fast(inp), py_ad.step_fast(inp)
    assert all(abs(float(a) - float(b)) < 1e-12 for a, b in zip(f_ffi, f_py))
    ffi_ad.set_ablations(m1=False); py_ad.set_ablations(m1=False)
    assert abs(ffi_ad.step_fast(inp)[0] - py_ad.step_fast(inp)[0]) < 1e-12

    # 3) Verify multi-rate dt > 10 ms sub-stepping & SOT-0 (indent_n=0, meas_fn>0) + alpha_hertz==1.5:
    inp_sot0 = ControlStepInputC(
        dt=0.050, pos_t=(0.0, 0.0), vel_t=(0.01, 0.0), target_pos_t=(0.003, 0.0), target_vel_t=(0.02, 0.0),
        indent_n=0.0, vel_n=0.0, target_force_n=0.75, meas_force_n=0.72, meas_force_t=(0.12, 0.0),
        temperature_c=25.0, tactile=TactileSampleC(0.0, (0.0, 0.0), 0.0, 0.0, 1.0), contact_active=1,
    )
    ffi_ad.reset(); py_ad.reset()
    sot0_out = py_ad.step_fast(inp_sot0)
    assert sot0_out[0] > 0.0 and sot0_out[3] == 0.0 and abs(py_ad.state_snapshot()["alpha_hertz"] - 1.5) < 1e-12
    assert mod.detect_sensor_tier_id(0.0, 0.0, [0.0, 0.0], 0.0, 0.0) == 0
    assert mod.detect_sensor_tier_id(0.001, 0.0, [0.0, 0.0], 0.0, 0.0) == 1
    assert mod.detect_sensor_tier_id(0.0, 0.0, [0.0, 0.25], 0.0, 0.0) == 2

    # 4) Verify PyBaselineController (dr/rma/asap) & AblationFlags constructor:
    _ = mod.PyCoreController(1.0, 0.01, 0.001, mod.AblationFlags(m1=False))
    for kind in ("dr", "rma", "asap"):
        bc = mod.PyBaselineController(kind, 1.0, 0.01, 0.001)
        out_b = bc.step_fast(0.001, [0.0, 0.0], [0.01, 0.0], [0.003, 0.0], [0.02, 0.0], 0.0001, 0.0, 0.75, 0.70, [0.1, 0.0], 25.0, 0.70, [0.1, 0.0], 0.12, 0.06, 1.0, True)
        assert out_b[0] > 0.0
    ffi_ad.close(); py_ad.close()

    lib = load_native_lib()
    m4 = lib.sim2real_run_m4_summary()
    assert m4.episodes == 92 and m4.passivity_violation == 0.0 and m4.max_reflux_ulp == 0
    assert m4.fisher_rho_leak < 1e-6 and m4.rg_invariance_err < 1e-8
    print(
        f"PYTHON_BOTH_BACKENDS_PASS | pyo3==ctypes_ffi (10-field+state+fast+ablation<1e-12) | "
        f"episodes={m4.episodes} | leak={formal['ffi_fisher_leak']:.3e} | m4_p999={m4.risk_p999:.4f} | "
        f"k2_stress={m4.k2_stress_p999:.4f} | rg={m4.rg_invariance_err:.3e}"
    )


if __name__ == "__main__":
    main()
