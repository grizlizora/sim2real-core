"""Thin Python 3.11+ adapter supporting BOTH PyO3 `sim2real_core` & ctypes C-ABI identically."""
from __future__ import annotations

import ctypes, importlib
from typing import Any
from sim2real_ctypes import (
    ContactStateC, ControlStepInputC, ControlStepOutputC, Sim2RealM4SummaryC,
    TactileSampleC, WrenchSplitC, load_native_lib,
)

__all__ = [
    "ContactStateC", "ControlStepInputC", "ControlStepOutputC", "Sim2RealGymAdapter",
    "Sim2RealM4SummaryC", "TactileSampleC", "WrenchSplitC", "load_native_lib", "try_import_pyo3",
]


def try_import_pyo3() -> Any | None:
    try:
        return importlib.import_module("sim2real_core")
    except ImportError:
        return None


class Sim2RealGymAdapter:
    """Thin MuJoCo/LeRobot/Gymnasium bridge with 100% parity across PyO3 & ctypes FFI."""

    def __init__(
        self, m_ref: float = 1.0, l_ref: float = 0.01, t_ref: float = 0.001,
        backend: str = "auto", ablations: tuple[bool, ...] | None = None,
    ) -> None:
        self._pyo3 = try_import_pyo3() if backend in ("auto", "pyo3") else None
        self._handle: Any = None
        self._lib: ctypes.CDLL | None = None
        if self._pyo3 is not None:
            self._ctrl = self._pyo3.PyCoreController(m_ref, l_ref, t_ref)
            self.backend = "pyo3"
        elif backend == "pyo3":
            raise ImportError("PyO3 module `sim2real_core` is not importable")
        else:
            self._lib = load_native_lib()
            self._handle = self._lib.sim2real_core_new(m_ref, l_ref, t_ref)
            self.backend = "ctypes_ffi"
        if ablations is not None:
            self.set_ablations(*ablations)

    def reset(self, m_ref: float = 1.0, l_ref: float = 0.01, t_ref: float = 0.001) -> None:
        if self.backend == "pyo3":
            self._ctrl.reset(m_ref, l_ref, t_ref)
        else:
            assert self._lib is not None and self._handle is not None
            self._lib.sim2real_core_reset(self._handle, m_ref, l_ref, t_ref)

    def set_ablations(
        self, m1: bool = True, m2: bool = True, m3: bool = True, m4: bool = True,
        m5: bool = True, m6: bool = True, m7_m8: bool = True,
    ) -> None:
        if self.backend == "pyo3":
            assert self._pyo3 is not None
            self._ctrl.set_ablations(self._pyo3.AblationFlags(m1, m2, m3, m4, m5, m6, m7_m8))
        else:
            assert self._lib is not None and self._handle is not None
            rc = self._lib.sim2real_core_set_ablations(
                self._handle, int(m1), int(m2), int(m3), int(m4), int(m5), int(m6), int(m7_m8),
            )
            if rc != 0:
                raise RuntimeError("sim2real_core_set_ablations returned non-zero")

    def _pyo3_args(self, inp: ControlStepInputC) -> tuple[Any, ...]:
        return (
            inp.dt, [inp.pos_t[0], inp.pos_t[1]], [inp.vel_t[0], inp.vel_t[1]],
            [inp.target_pos_t[0], inp.target_pos_t[1]], [inp.target_vel_t[0], inp.target_vel_t[1]],
            inp.indent_n, inp.vel_n, inp.target_force_n, inp.meas_force_n, [inp.meas_force_t[0], inp.meas_force_t[1]],
            inp.temperature_c, inp.tactile.c_norm, [inp.tactile.c_shear[0], inp.tactile.c_shear[1]],
            inp.tactile.edge_ratio, inp.tactile.hf_energy, inp.tactile.lf_energy, bool(inp.contact_active),
        )

    def step_fast(self, inp: ControlStepInputC) -> tuple[float, float, float, float, float, float, int, float]:
        if self.backend == "pyo3":
            return tuple(self._ctrl.step_fast(*self._pyo3_args(inp)))  # type: ignore[return-value]
        o = self.step(inp)
        return (o.cmd_force_n, o.cmd_force_t[0], o.cmd_force_t[1], o.chi_precursor, o.yield_index, o.abf_index, int(o.lex_level), o.passivity_violation)

    def step_dict(self, inp: ControlStepInputC) -> dict[str, Any]:
        if self.backend == "pyo3":
            return dict(self._ctrl.step(*self._pyo3_args(inp)))
        out = self.step(inp); w = out.wrench
        return {
            "cmd_force_n": out.cmd_force_n, "cmd_force_t": [out.cmd_force_t[0], out.cmd_force_t[1]],
            "wrench": {"cons_n": w.cons_n, "diss_t": [w.diss_t[0], w.diss_t[1]], "mem_n": w.mem_n,
                       "mem_t": [w.mem_t[0], w.mem_t[1]], "res_perp": [w.res_perp[i] for i in range(4)]},
            "chi_precursor": out.chi_precursor, "yield_index": out.yield_index, "abf_index": out.abf_index,
            "ep2_kappa": out.ep2_kappa, "probing_active": int(out.probing_active),
            "lex_level": int(out.lex_level), "passivity_violation": out.passivity_violation,
        }

    def step(self, inp: ControlStepInputC) -> ControlStepOutputC:
        if self.backend == "pyo3":
            d = self.step_dict(inp); w = d["wrench"]
            return ControlStepOutputC(
                cmd_force_n=float(d["cmd_force_n"]), cmd_force_t=(float(d["cmd_force_t"][0]), float(d["cmd_force_t"][1])),
                wrench=WrenchSplitC(float(w["cons_n"]), (float(w["diss_t"][0]), float(w["diss_t"][1])), float(w["mem_n"]),
                                    (float(w["mem_t"][0]), float(w["mem_t"][1])), tuple(float(x) for x in w["res_perp"])),
                chi_precursor=float(d["chi_precursor"]), yield_index=float(d["yield_index"]), abf_index=float(d["abf_index"]),
                ep2_kappa=float(d["ep2_kappa"]), probing_active=int(d["probing_active"]),
                lex_level=int(d["lex_level"]), passivity_violation=float(d["passivity_violation"]),
            )
        assert self._lib is not None and self._handle is not None
        out = ControlStepOutputC()
        if self._lib.sim2real_core_step(self._handle, ctypes.byref(inp), ctypes.byref(out)) != 0:
            raise RuntimeError("sim2real_core_step returned non-zero")
        return out

    def state_snapshot(self) -> dict[str, float]:
        if self.backend == "pyo3":
            return {k: float(v) for k, v in self._ctrl.state_snapshot().items()}
        assert self._lib is not None and self._handle is not None
        st = ContactStateC()
        if self._lib.sim2real_core_state(self._handle, ctypes.byref(st)) != 0:
            raise RuntimeError("sim2real_core_state returned non-zero")
        return {
            "mu_hat": float(st.mu_hat), "stiff_hat": float(st.stiff_hat), "tank_energy": float(st.tank_energy),
            "theta_age": float(st.theta_age), "chi_precursor": float(st.chi_precursor),
            "alpha_hertz": float(st.alpha_hertz), "delta_temp": float(st.delta_temp),
        }

    def close(self) -> None:
        if self._lib is not None and self._handle:
            self._lib.sim2real_core_free(self._handle); self._handle = None

    def __del__(self) -> None:
        self.close()
