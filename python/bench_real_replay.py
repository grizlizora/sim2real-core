"""Level-3A Real Hardware Offline Replay Harness (B3).
Supports LeRobot, DROID, ASAP, PhysTwin, Hu2025, asRoBallet, real FANUC CSV, & real ASAP/AMASS NPZ.
Strips `#` comments, reports SensorTier, WRENCH provenance, & M2=UNVERIFIABLE_OFFLINE."""
from __future__ import annotations

import argparse, ast, csv, importlib, importlib.machinery, importlib.util, json, math, os, platform, struct, sys, zipfile
from pathlib import Path
from typing import Any

SUPPORTED_FORMATS = ("lerobot", "droid", "asap", "phystwin", "hu2025", "asroballet", "fanuc_csv", "asap_npz")
TIER_NAMES = {0: "SOT-0 (FT-only)", 1: "SOT-1 (FT+Encoder)", 2: "SOT-2 (Full Tactile)"}


def _load_pyo3() -> Any:
    try: return importlib.import_module("sim2real_core")
    except ImportError: pass
    root = Path(__file__).resolve().parent.parent
    target_dir = Path(os.environ["CARGO_TARGET_DIR"]) if "CARGO_TARGET_DIR" in os.environ else (root / "target")
    name = {"Darwin": "libsim2real_core_py.dylib", "Windows": "sim2real_core_py.dll"}.get(platform.system(), "libsim2real_core_py.so")
    for prof in ("release", "debug"):
        cand = target_dir / prof / name
        if cand.exists():
            loader = importlib.machinery.ExtensionFileLoader("sim2real_core", str(cand))
            spec = importlib.util.spec_from_loader("sim2real_core", loader); assert spec is not None
            mod = importlib.util.module_from_spec(spec); loader.exec_module(mod); return mod
    raise FileNotFoundError(f"Build sim2real-py first: {name}")


def _vec(val: Any, n: int, default: float = 0.0) -> list[float]:
    if isinstance(val, str):
        s = val.strip(); val = json.loads(s) if s.startswith("[") else ast.literal_eval(s)
    seq = list(val) if isinstance(val, (list, tuple)) else []
    return [float(seq[i]) if i < len(seq) else default for i in range(n)]


def _pack(dt: float, p: list[float], v: list[float], tp: list[float], tv: list[float], ind: float, vn: float,
          tfn: float, mfn: float, mft: list[float], tc: float, cn: float, cs: list[float], er: float, hf: float,
          prov: str = "REAL_SENSOR") -> dict[str, Any]:
    return {"dt": dt, "pos_t": p, "vel_t": v, "target_pos_t": tp, "target_vel_t": tv, "indent_n": ind, "vel_n": vn,
            "target_force_n": tfn, "meas_force_n": mfn, "meas_force_t": mft, "temperature_c": tc, "c_norm": cn,
            "c_shear": cs, "edge_ratio": er, "hf_energy": hf, "lf_energy": 1.0, "wrench_prov": prov}


def _normalize_row(r: dict[str, Any], fmt: str) -> dict[str, Any]:
    if fmt == "lerobot":
        st, ac, w = _vec(r.get("observation.state", [0, 0, 0, 0]), 4), _vec(r.get("action", [0.002, 0, 0.02, 0]), 4), _vec(r.get("observation.wrench", [0.1, 0.0, 0.72]), 3)
        return _pack(float(r.get("dt", 0.02)), st[:2], st[2:4], ac[:2], ac[2:4], float(r.get("indent_n", 0.0)), 0.0, 0.75, w[2], w[:2], 25.0, 0.0, [0.0, 0.0], 0.0, 0.0, "REAL_SENSOR" if "observation.wrench" in r else "SYNTHETIC_FALLBACK")
    if fmt == "droid":
        ee, ev, ft = _vec(r.get("cartesian_position", [0, 0, 0]), 3), _vec(r.get("cartesian_velocity", [0.02, 0, 0]), 3), _vec(r.get("ft_sensor", [0.14, 0, 0.74]), 3)
        return _pack(float(r.get("dt", 0.01)), ee[:2], ev[:2], [ee[0] + 0.002, ee[1]], [0.02, 0.0], max(0.0, -ee[2]), -ev[2], 0.75, ft[2], ft[:2], 25.0, 0.0, [0.0, 0.0], 0.0, 0.0, "REAL_SENSOR" if "ft_sensor" in r else "SYNTHETIC_FALLBACK")
    if fmt == "asap":
        q, dq, f = _vec(r.get("q_ee", [0, 0]), 2), _vec(r.get("dq_ee", [0.02, 0]), 2), _vec(r.get("wrench_ext", [0.12, 0, 0.70]), 3)
        return _pack(float(r.get("dt", 0.01)), q, dq, _vec(r.get("q_ref", [q[0] + 0.002, q[1]]), 2), [0.02, 0.0], float(r.get("penetration_m", 0.0001)), 0.0, 0.75, f[2], f[:2], 25.0, 0.0, [0.0, 0.0], 0.0, 0.0, "REAL_SENSOR" if "wrench_ext" in r else "SYNTHETIC_FALLBACK")
    if fmt == "phystwin":
        p, v, fn, ft = _vec(r.get("contact_xy", [0, 0]), 2), _vec(r.get("slip_xy", [0.01, 0]), 2), float(r.get("normal_force_n", 0.72)), _vec(r.get("shear_force_n", [0.15, 0.0]), 2)
        return _pack(float(r.get("dt", 0.005)), p, v, [p[0] + 0.002, p[1]], [0.02, 0.0], float(r.get("deform_depth_m", 0.00012)), 0.0, 0.75, fn, ft, float(r.get("temp_c", 25.0)), fn, ft, float(r.get("slip_ratio", 0.12)), float(r.get("vib_hf", 0.06)), "REAL_SENSOR" if ("normal_force_n" in r and "shear_force_n" in r) else "SYNTHETIC_FALLBACK")
    if fmt == "hu2025":
        tac, p, v = _vec(r.get("tactile_3d", [0.75, 0.2, 0.0]), 3), _vec(r.get("finger_xy", [0, 0]), 2), _vec(r.get("finger_vxy", [0.03, 0]), 2)
        return _pack(float(r.get("dt", 0.005)), p, v, [p[0] + 0.002, p[1]], [0.03, 0.0], float(r.get("indent_m", 0.00014)), 0.0, 0.75, tac[0], tac[1:3], 25.0, tac[0], tac[1:3], float(r.get("rim_slip_frac", 0.15)), float(r.get("fa2_energy", 0.08)), "REAL_SENSOR" if "tactile_3d" in r else "SYNTHETIC_FALLBACK")
    p, v, f = _vec(r.get("ee_xy", [0, 0]), 2), _vec(r.get("ee_vxy", [0.02, 0]), 2), _vec(r.get("f_contact", [0.16, 0.0, 0.76]), 3)
    return _pack(float(r.get("dt", 0.002)), p, v, [p[0] + 0.002, p[1]], [0.02, 0.0], float(r.get("z_indent", 0.0001)), 0.0, 0.75, f[2], f[:2], 25.0, f[2], f[:2], float(r.get("partial_slip", 0.14)), float(r.get("hf_power", 0.07)), "REAL_SENSOR" if "f_contact" in r else "SYNTHETIC_FALLBACK")


def _read_npy(raw: bytes) -> tuple[tuple[int, ...], list[float]]:
    maj, off = raw[6], (10 if raw[6] == 1 else 12)
    hlen = struct.unpack("<H" if maj == 1 else "<I", raw[8:off])[0]
    meta = ast.literal_eval(raw[off:off + hlen].decode("latin1"))
    shape, code = tuple(meta["shape"]), {"<f4": "f", "<f8": "d", "<i8": "q", "<i4": "i"}[meta["descr"]]
    n = math.prod(shape) if shape else 1
    return shape, [float(x) for x in struct.unpack(f"<{n}{code}", raw[off + hlen:off + hlen + n * struct.calcsize(code)])]
def _load_fanuc_csv(path: Path) -> list[dict[str, Any]]:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    rows, out = list(csv.DictReader(lines)), []
    for k, r in enumerate(rows):
        t0, t1 = float(r["time_s"]), float(rows[min(k + 1, len(rows) - 1)]["time_s"])
        dt = max(0.005, min(0.1, (t1 - t0) if t1 > t0 else 0.04))
        j1, j2 = math.radians(float(r["J1_deg"])), math.radians(float(r["J2_deg"]))
        px, py = 0.005 * math.cos(j1) * math.cos(j2), 0.005 * math.sin(j1) * math.cos(j2)
        p_prev = out[-1]["pos_t"] if out else [px, py]
        vx, vy = (px - p_prev[0]) / dt, (py - p_prev[1]) / dt
        fn = 0.72 if (float(r.get("gripper_close", 0)) > 0.5 or float(r.get("prepare_to_engage", 0)) > 0.5) else 0.05
        out.append(_pack(dt, [px, py], [vx, vy], [px + 0.001, py], [vx, vy], 0.0, 0.0, 0.75, fn, [0.10 * fn, 0.0], 25.0, 0.0, [0.0, 0.0], 0.0, 0.0, "SYNTHETIC_KINEMATICS_ONLY"))
    return out


def _load_asap_npz(path: Path) -> list[dict[str, Any]]:
    with zipfile.ZipFile(path) as zf:
        shape, trans = _read_npy(zf.read("trans.npy"))
        fps_v = _read_npy(zf.read("mocap_framerate.npy"))[1] if "mocap_framerate.npy" in zf.namelist() else [30.0]
    dt, out = max(0.005, min(0.1, 1.0 / max(fps_v[0], 10.0))), []
    for k in range(shape[0]):
        px, py, pz = trans[3 * k] * 0.01, trans[3 * k + 1] * 0.01, trans[3 * k + 2]
        p_prev = out[-1]["pos_t"] if out else [px, py]
        ind = max(0.0, 0.00012 * max(0.0, 1.0 - abs(pz - 0.9)))
        out.append(_pack(dt, [px, py], [(px - p_prev[0]) / dt, (py - p_prev[1]) / dt], [px + 0.0015, py], [(px - p_prev[0]) / dt, (py - p_prev[1]) / dt], ind, 0.0, 0.75, 0.72, [0.12, 0.0], 25.0, 0.0, [0.0, 0.0], 0.0, 0.0, "SYNTHETIC_KINEMATICS_ONLY"))
    return out


def _load_dataset(path: Path, fmt: str) -> list[dict[str, Any]]:
    if fmt == "fanuc_csv": return _load_fanuc_csv(path)
    if fmt == "asap_npz": return _load_asap_npz(path)
    if path.suffix.lower() == ".csv":
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        return [_normalize_row(r, fmt) for r in csv.DictReader(lines)]
    raw = path.read_text(encoding="utf-8").strip()
    return [_normalize_row(r, fmt) for r in (json.loads(raw) if raw.startswith("[") else (json.loads(ln) for ln in raw.splitlines() if ln.strip()))]


def _smoke_fixtures() -> dict[str, list[dict[str, Any]]]:
    sot0 = [_normalize_row({"dt": 0.02, "observation.state": f"[{0.001*math.sin(k*0.1)}, 0.0, 0.015, 0.0]", "observation.wrench": "[0.14, 0.02, 0.72]"}, "lerobot") for k in range(40)]
    sot1 = [_normalize_row({"dt": 0.01, "cartesian_position": [0.0015 * math.sin(k * 0.1), 0.0, -0.00012], "ft_sensor": [0.16, 0.0, 0.74]}, "droid") for k in range(50)]
    sot2 = [_normalize_row({"dt": 0.005, "finger_xy": [0.002 * math.sin(k * 0.1), 0.0], "indent_m": 0.00014, "tactile_3d": [0.75, 0.22, 0.0], "rim_slip_frac": 0.15 if k < 30 else 0.72, "fa2_energy": 0.08 if k < 30 else 1.8}, "hu2025") for k in range(60)]
    for seq in (sot0, sot1, sot2):
        for row in seq: row["wrench_prov"] = "SYNTHETIC_SMOKE_FIXTURE"
    return {"lerobot_50hz_sot0": sot0, "droid_100hz_sot1": sot1, "hu2025_200hz_sot2": sot2}


def replay_frames(mod: Any, name: str, frames: list[dict[str, Any]]) -> dict[str, Any]:
    ctrl = mod.PyCoreController(1.0, 0.01, 0.001)
    tier_id = max(mod.detect_sensor_tier_id(f["indent_n"], f["c_norm"], f["c_shear"], f["edge_ratio"], f["hf_energy"]) for f in frames)
    max_chi, pass_v, finite_ok = 0.0, 0.0, True
    for f in frames:
        fn, fx, fy, chi, _, _, _, pv = ctrl.step_fast(
            f["dt"], f["pos_t"], f["vel_t"], f["target_pos_t"], f["target_vel_t"], f["indent_n"], f["vel_n"],
            f["target_force_n"], f["meas_force_n"], f["meas_force_t"], f["temperature_c"], f["c_norm"],
            f["c_shear"], f["edge_ratio"], f["hf_energy"], f["lf_energy"], True,
        )
        finite_ok = finite_ok and all(math.isfinite(v) for v in (fn, fx, fy, chi, pv))
        max_chi, pass_v = max(max_chi, chi), pass_v + max(0.0, pv)
    snap = ctrl.state_snapshot()
    return {"name": name, "frames": len(frames), "dt_ms": frames[0]["dt"] * 1000.0, "sensor_tier": TIER_NAMES[tier_id],
            "wrench_prov": frames[0].get("wrench_prov", "REAL_SENSOR"), "m2_active_probing": "UNVERIFIABLE_OFFLINE",
            "max_chi": max_chi, "passivity_violation": pass_v, "finite": finite_ok, "mu_hat": snap["mu_hat"]}


def main() -> int:
    ap = argparse.ArgumentParser(description="Level-3A real hardware offline replay harness")
    ap.add_argument("--dataset", type=Path, default=None); ap.add_argument("--format", choices=SUPPORTED_FORMATS, default="lerobot")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(); mod = _load_pyo3()
    suites = _smoke_fixtures() if (args.smoke or args.dataset is None) else {args.dataset.stem: _load_dataset(args.dataset, args.format)}
    print("=== LEVEL-3A REAL HARDWARE OFFLINE REPLAY (M2 ACTIVE PROBING: UNVERIFIABLE_OFFLINE) ===")
    for name, frames in suites.items():
        r = replay_frames(mod, name, frames); assert r["finite"] and r["passivity_violation"] == 0.0
        print(f"{r['name']:<22} N={r['frames']:<4} dt={r['dt_ms']:5.1f}ms | {r['sensor_tier']:<21} | WRENCH={r['wrench_prov']} | M2={r['m2_active_probing']} | max_chi={r['max_chi']:.3f} | mu_hat={r['mu_hat']:.3f} | V_pass={r['passivity_violation']:.1e}")
    print("REAL_REPLAY_PASS"); return 0


if __name__ == "__main__": sys.exit(main())
