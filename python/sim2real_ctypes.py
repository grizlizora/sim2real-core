"""C-ABI ctypes struct layouts & shared library loader for sim2real-ffi."""
from __future__ import annotations

import ctypes, os, platform
from pathlib import Path


class TactileSampleC(ctypes.Structure):
    _fields_ = [("c_norm", ctypes.c_double), ("c_shear", ctypes.c_double * 2),
                ("edge_ratio", ctypes.c_double), ("hf_energy", ctypes.c_double), ("lf_energy", ctypes.c_double)]


class WrenchSplitC(ctypes.Structure):
    _fields_ = [("cons_n", ctypes.c_double), ("diss_t", ctypes.c_double * 2),
                ("mem_n", ctypes.c_double), ("mem_t", ctypes.c_double * 2), ("res_perp", ctypes.c_double * 4)]


class ControlStepInputC(ctypes.Structure):
    _fields_ = [("dt", ctypes.c_double), ("pos_t", ctypes.c_double * 2), ("vel_t", ctypes.c_double * 2),
                ("target_pos_t", ctypes.c_double * 2), ("target_vel_t", ctypes.c_double * 2),
                ("indent_n", ctypes.c_double), ("vel_n", ctypes.c_double), ("target_force_n", ctypes.c_double),
                ("meas_force_n", ctypes.c_double), ("meas_force_t", ctypes.c_double * 2),
                ("temperature_c", ctypes.c_double), ("tactile", TactileSampleC), ("contact_active", ctypes.c_uint8)]


class ControlStepOutputC(ctypes.Structure):
    _fields_ = [("cmd_force_n", ctypes.c_double), ("cmd_force_t", ctypes.c_double * 2),
                ("wrench", WrenchSplitC), ("chi_precursor", ctypes.c_double), ("yield_index", ctypes.c_double),
                ("abf_index", ctypes.c_double), ("ep2_kappa", ctypes.c_double),
                ("probing_active", ctypes.c_uint8), ("lex_level", ctypes.c_uint8), ("passivity_violation", ctypes.c_double)]


class ContactStateC(ctypes.Structure):
    _fields_ = [("pga_q", ctypes.c_double * 8), ("gap_n", ctypes.c_double), ("vel_n", ctypes.c_double),
                ("vel_t", ctypes.c_double * 2), ("theta_age", ctypes.c_double), ("oust_n", ctypes.c_double * 4),
                ("oust_t", ctypes.c_double * 4), ("psi_damage", ctypes.c_double * 2), ("wear", ctypes.c_double),
                ("delta_temp", ctypes.c_double), ("plastic_strain", ctypes.c_double), ("chi_precursor", ctypes.c_double),
                ("alpha_hertz", ctypes.c_double), ("mu_hat", ctypes.c_double), ("stiff_hat", ctypes.c_double),
                ("tank_energy", ctypes.c_double)]


class Sim2RealM4SummaryC(ctypes.Structure):
    _fields_ = [("episodes", ctypes.c_uint32), ("risk_p999", ctypes.c_double), ("k1_max_slip", ctypes.c_double),
                ("k1_lead_ms", ctypes.c_double), ("k2_stress_p999", ctypes.c_double), ("k3_chattering_rms", ctypes.c_double),
                ("k4_drift_ratio", ctypes.c_double), ("prod_efficiency", ctypes.c_double),
                ("passivity_violation", ctypes.c_double), ("fisher_rho_leak", ctypes.c_double),
                ("rg_invariance_err", ctypes.c_double), ("max_reflux_ulp", ctypes.c_int64), ("hash_digest", ctypes.c_uint64)]


def load_native_lib(root: Path | None = None) -> ctypes.CDLL:
    base = root or Path(__file__).resolve().parent.parent
    target_dir = Path(os.environ["CARGO_TARGET_DIR"]) if "CARGO_TARGET_DIR" in os.environ else (base / "target")
    lib_name = {"Darwin": "libsim2real_core.dylib", "Windows": "sim2real_core.dll"}.get(platform.system(), "libsim2real_core.so")
    for profile in ("release", "debug"):
        cand = target_dir / profile / lib_name
        if cand.exists():
            lib = ctypes.CDLL(str(cand))
            lib.sim2real_contact_state_size.restype = ctypes.c_size_t
            lib.sim2real_core_new.argtypes, lib.sim2real_core_new.restype = [ctypes.c_double] * 3, ctypes.c_void_p
            lib.sim2real_core_reset.argtypes, lib.sim2real_core_reset.restype = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double], ctypes.c_int32
            lib.sim2real_core_set_ablations.argtypes = [ctypes.c_void_p] + [ctypes.c_uint8] * 7
            lib.sim2real_core_set_ablations.restype = ctypes.c_int32
            lib.sim2real_core_free.argtypes = [ctypes.c_void_p]
            lib.sim2real_core_step.argtypes, lib.sim2real_core_step.restype = [ctypes.c_void_p, ctypes.POINTER(ControlStepInputC), ctypes.POINTER(ControlStepOutputC)], ctypes.c_int32
            lib.sim2real_core_state.argtypes, lib.sim2real_core_state.restype = [ctypes.c_void_p, ctypes.POINTER(ContactStateC)], ctypes.c_int32
            lib.sim2real_fisher_leak.restype = ctypes.c_double
            lib.sim2real_run_m4_summary.restype = Sim2RealM4SummaryC
            return lib
    raise FileNotFoundError(f"Build Rust FFI first: cargo build --release -p sim2real-ffi ({lib_name})")
