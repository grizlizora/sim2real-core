"""Tier-2 External 3D Physics Benchmark: Native MuJoCo 5-geom peg-in-hole.
Separates table contact friction (with corrected action-on-surface sign [-ft_x, -ft_y]) from side-wall
collisions, and evaluates BOTH plain tracking+oil AND NIST-style K1/K2/K3/K4 multi-stress."""
from __future__ import annotations

import argparse, importlib.machinery, importlib.util, math, os, platform, sys, time
from pathlib import Path
from typing import Any

MJCF_MODEL = """<mujoco model="sim2real_5geom_peg_in_hole">
  <option timestep="0.001" integrator="implicitfast" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="table" type="plane" size="0.5 0.5 0.01" friction="0.6 0.005 0.0001" solref="0.008 1"/>
    <geom name="hole_left" type="box" pos="0.018 0 0.012" size="0.006 0.02 0.012" friction="0.55 0.005 0.0001"/>
    <geom name="hole_right" type="box" pos="-0.018 0 0.012" size="0.006 0.02 0.012" friction="0.55 0.005 0.0001"/>
    <body name="finger_peg" pos="0 0 0.023">
      <joint name="jx" type="slide" axis="1 0 0" damping="0.8"/>
      <joint name="jy" type="slide" axis="0 1 0" damping="0.8"/>
      <joint name="jz" type="slide" axis="0 0 1" damping="1.2"/>
      <inertial pos="0 0 0" mass="0.1" diaginertia="0.0001 0.0001 0.0001"/>
      <geom name="core" type="sphere" pos="0 0 -0.016" size="0.007" priority="1" friction="0.55 0.005 0.0001" solref="0.006 1"/>
      <geom name="rim_px" type="sphere" pos="0.006 0 -0.020" size="0.003" priority="1" friction="0.55 0.005 0.0001" solref="0.008 1"/>
      <geom name="rim_nx" type="sphere" pos="-0.006 0 -0.020" size="0.003" priority="1" friction="0.55 0.005 0.0001" solref="0.008 1"/>
      <geom name="rim_py" type="sphere" pos="0 0.006 -0.020" size="0.003" priority="1" friction="0.55 0.005 0.0001" solref="0.008 1"/>
      <geom name="rim_ny" type="sphere" pos="0 -0.006 -0.020" size="0.003" priority="1" friction="0.55 0.005 0.0001" solref="0.008 1"/>
    </body>
  </worldbody>
  <actuator>
    <general name="fx" joint="jx" gainprm="1" ctrllimited="true" ctrlrange="-6 6"/>
    <general name="fy" joint="jy" gainprm="1" ctrllimited="true" ctrlrange="-6 6"/>
    <general name="fz" joint="jz" gainprm="1" ctrllimited="true" ctrlrange="-6 6"/>
  </actuator>
</mujoco>"""


def _load_pyo3() -> Any:
    try: return importlib.import_module("sim2real_core")
    except ImportError: pass
    root = Path(__file__).resolve().parent.parent
    tdir = Path(os.environ["CARGO_TARGET_DIR"]) if "CARGO_TARGET_DIR" in os.environ else (root / "target")
    name = {"Darwin": "libsim2real_core_py.dylib", "Windows": "sim2real_core_py.dll"}.get(platform.system(), "libsim2real_core_py.so")
    for prof in ("release", "debug"):
        cand = tdir / prof / name
        if cand.exists():
            loader = importlib.machinery.ExtensionFileLoader("sim2real_core", str(cand))
            spec = importlib.util.spec_from_loader("sim2real_core", loader); assert spec is not None
            mod = importlib.util.module_from_spec(spec); loader.exec_module(mod); return mod
    raise FileNotFoundError(f"Build sim2real-py first: {name}")


def run_episode(mj: Any, np: Any, ctrl: Any, steps: int, stress_mode: bool = False) -> dict[str, float]:
    model, data = mj.MjModel.from_xml_string(MJCF_MODEL), None
    data = mj.MjData(model)
    table_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "table")
    wall_ids = {mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, n) for n in ("hole_left", "hole_right")}
    core_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "core")
    rim_ids = {mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, f"rim_{s}") for s in ("px", "nx", "py", "ny")}
    ctrl.reset(0.1, 0.01, 0.01); lag_buf = [(0.0, 0.0, -0.75)] * 10
    max_slip, max_stress, wall_max, err_sum, chat_sq, prev_vx, checksum = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    ev, rim_hist, c_buf, v_buf = steps // 2, [], np.zeros(6), np.zeros(6)
    mj.mj_forward(model, data)
    for t in range(steps):
        if ev - 28 <= t < ev:
            frac = (t - (ev - 28)) / 28.0
            for rid in rim_ids: model.geom_friction[rid, 0] = 0.55 * (1.0 - 0.78 * frac) + 0.12 * (0.78 * frac)
        elif t >= ev:
            model.geom_friction[core_id, 0] = 0.12
            for rid in rim_ids: model.geom_friction[rid, 0] = 0.12
            if stress_mode:
                model.geom_solref[core_id, 0] = 0.022
                for rid in rim_ids: model.geom_solref[rid, 0] = 0.026
        fn, ft_x, ft_y, wall_f, rim_slip, rim_vt = 0.0, 0.0, 0.0, 0.0, 0, 0.0
        for ci in range(data.ncon):
            con = data.contact[ci]; mj.mj_contactForce(model, data, ci, c_buf)
            f_w = np.asarray(con.frame, dtype=float).reshape(3, 3).T @ c_buf[:3]
            if con.geom1 in wall_ids or con.geom2 in wall_ids:
                wall_f += math.hypot(float(f_w[0]), float(f_w[1]), float(f_w[2])); continue
            if con.geom1 == table_id or con.geom2 == table_id:
                f_peg = (1.0 if con.geom1 == table_id else -1.0) * f_w
                fn += abs(float(f_peg[2])); ft_x += float(f_peg[0]); ft_y += float(f_peg[1])
                rgid = con.geom2 if con.geom2 in rim_ids else (con.geom1 if con.geom1 in rim_ids else -1)
                if rgid >= 0:
                    mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_GEOM, rgid, v_buf, 0)
                    rim_vt += math.hypot(float(v_buf[3]), float(v_buf[4]))
                    if math.hypot(float(c_buf[1]), float(c_buf[2])) > 0.7 * float(model.geom_friction[rgid, 0]) * abs(float(c_buf[0])): rim_slip += 1
        rim_hist.append(rim_vt / 4.0)
        if len(rim_hist) > 8: rim_hist.pop(0)
        mrv = sum(rim_hist) / len(rim_hist); hf_e = sum((v - mrv) ** 2 for v in rim_hist) / len(rim_hist)
        er, tau, amp_x = min(0.99, rim_slip / 4.0), t * 0.01, (0.0055 if stress_mode else 0.0035)
        tx, ty, tvx, tvy = amp_x * math.sin(0.65 * tau), 0.0018 * (1.0 - math.cos(0.5 * tau)), amp_x * 6.5 * math.cos(0.65 * tau), 0.009 * math.sin(0.5 * tau)
        px, py, pz, vx, vy, vz = float(data.qpos[0]), float(data.qpos[1]), float(data.qpos[2]), float(data.qvel[0]), float(data.qvel[1]), float(data.qvel[2])
        indent, ft_surf = max(0.0, -pz), [-ft_x, -ft_y]
        cmd_fn, cmd_fx, cmd_fy, _, _, _, _, _ = ctrl.step_fast(
            0.001, [px, py], [vx, vy], [tx, ty], [tvx, tvy], indent, -vz,
            0.75, fn, ft_surf, 25.0, fn, ft_surf, er, hf_e, 1.0, indent > 0.0 or fn > 0.0,
        )
        lag_buf.append((cmd_fx, cmd_fy, -cmd_fn + 0.1 * 9.81)); lag_buf.pop(0)
        data.ctrl[0], data.ctrl[1], data.ctrl[2] = lag_buf[-(9 if (stress_mode and t >= ev) else 3)]
        mj.mj_step(model, data)
        if t >= ev: chat_sq += (vx - prev_vx) ** 2
        prev_vx, max_slip, wall_max = vx, max(max_slip, math.hypot(vx - tvx, vy - tvy)), max(wall_max, wall_f)
        max_stress = max(max_stress, (math.hypot(fn, math.sqrt(3.0) * math.hypot(ft_x, ft_y)) + wall_f) / 1.2)
        err_sum += math.hypot(px - tx, py - ty); checksum += cmd_fn + cmd_fx
    snap = ctrl.state_snapshot() if hasattr(ctrl, "state_snapshot") else {"stiff_hat": 0.0, "mu_hat": 0.0}
    return {"max_slip": max_slip, "max_stress": max_stress, "wall_max": wall_max, "mean_err": err_sum / max(steps, 1),
            "chatter": math.sqrt(chat_sq / max(1, steps - ev)), "stiff_hat": snap["stiff_hat"], "mu_hat": snap["mu_hat"], "checksum": checksum}


def main() -> int:
    ap = argparse.ArgumentParser(description="Tier-1 MuJoCo 3D 5-geom compliant peg-in-hole + NIST stress benchmark")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--full", action="store_true")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if mujoco wheel is missing")
    args = ap.parse_args()
    try:
        import mujoco as mj  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        print("MUJOCO_3D_SKIP | `mujoco` wheel not installed. Install with: uv pip install mujoco")
        return 2 if args.strict else 0

    mod, steps, t0 = _load_pyo3(), (1200 if args.full and not args.smoke else 350), time.perf_counter()
    for label, sm in (("PLAIN_TRACKING_OIL", False), ("NIST_MULTI_STRESS_K1K2K3K4", True)):
        ctrls = [("Sim2Real_Core_M5", mod.PyCoreController(0.1, 0.01, 0.01)),
                 ("DR_Robust_PD", mod.PyBaselineController("dr", 0.1, 0.01, 0.01)),
                 ("RMA_10Hz", mod.PyBaselineController("rma", 0.1, 0.01, 0.01)),
                 ("ASAP_Markov_Delta", mod.PyBaselineController("asap", 0.1, 0.01, 0.01))]
        res = {n: run_episode(mj, np, c, steps, stress_mode=sm) for n, c in ctrls}
        det = abs(run_episode(mj, np, mod.PyCoreController(0.1, 0.01, 0.01), steps, stress_mode=sm)["checksum"] - res["Sim2Real_Core_M5"]["checksum"])
        print(f"=== TIER-1 MUJOCO 3D [{label}] ({steps} steps, det_diff={det:.2e}) ===")
        for n, r in res.items():
            extra = f" stiff={r['stiff_hat']:.1f} mu={r['mu_hat']:.3f}" if n == "Sim2Real_Core_M5" else ""
            print(f"{n:<20} slip={r['max_slip']:.4f} stress={r['max_stress']:.4f} wall={r['wall_max']:.3f} err={r['mean_err']:.6f} chat={r['chatter']:.5f}{extra}")
    print(f"MUJOCO_3D_WALL_MS={(time.perf_counter() - t0) * 1000.0:.1f}")
    return 0


if __name__ == "__main__": sys.exit(main())
