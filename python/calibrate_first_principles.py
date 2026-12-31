"""First-Principles Zero-Leakage RG-Regularized CPU Calibrator:
Relative Pareto barrier + zero-leakage RG log-barrier + control-variate delta loss +
1D coordinate warm-start + active-subspace Log-SNES + 3D QR-NM (< 20 s CPU)."""
from __future__ import annotations

import argparse, hashlib, importlib, importlib.machinery, importlib.util, json, math, os, platform, random, sys, time
from pathlib import Path
from typing import Any

SUBSPACE: list[tuple[str, float, float]] = [
    ("omega_n_nd", 0.16, 0.30), ("damping_zeta", 0.44, 0.72), ("mu_pe_vref_scale", 0.18, 0.65),
    ("mu_base_gain", 0.14, 0.48), ("mu_m3_gain", 0.20, 0.75), ("ff_base_gain", 0.76, 0.96),
    ("ff_l2_atten", 0.35, 0.75), ("ki_base", 0.0012, 0.0036), ("omega_m3_boost", 0.10, 0.40),
    ("ft_cone_scale", 1.10, 1.65), ("l2_fn_boost", 0.80, 1.70), ("l2_kd_brake", 0.25, 0.75),
]
TRAIN_SEEDS = (777_001, 777_002, 777_003, 777_004)


def _load_pyo3() -> Any:
    try:
        mod = importlib.import_module("sim2real_core")
        if hasattr(mod, "eval_params_suite"): return mod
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


def canonical_sha256(params: dict[str, float]) -> str:
    return hashlib.sha256(";".join(f"{k}={params[k]:.9f}" for k in sorted(params)).encode("ascii")).hexdigest()

def pack_json(params: dict[str, float]) -> str:
    ordered = {k: round(float(params[k]), 9) for k in sorted(params)}
    return json.dumps({"params": ordered, "params_sha256": canonical_sha256(ordered)})

def _loss(rep: dict[str, Any], nom: dict[str, Any] | None = None) -> float:
    if rep["any_nan_inf"] or rep["passivity_violation"] > 0.0 or rep["max_reflux_ulp"] != 0: return 1e9
    pen = 50.0 * max(0.0, rep["k2_stress_p999"] - 0.95) + 5.0 * max(0.0, 12.0 - rep["k1_lead_ms"]) + 40.0 * max(0.0, 0.80 - rep["prod_efficiency"])
    rg = float(rep.get("rg_invariance_err", 0.0))
    if rg > 1e-9: pen += 30.0 * (math.log10(rg) + 9.0) + (40.0 if rg >= 1e-8 else 0.0)
    if nom is not None:
        exs = (max(0.0, rep["risk_p999"] / (1.01 * max(1e-6, nom["risk_p999"])) - 1.0), max(0.0, rep["k1_max_slip"] / (1.02 * max(1e-6, nom["k1_max_slip"])) - 1.0),
               max(0.0, rep["k2_stress_p999"] / (1.02 * max(1e-6, nom["k2_stress_p999"])) - 1.0), max(0.0, rep["k3_chattering_rms"] / (1.05 * max(1e-6, nom["k3_chattering_rms"])) - 1.0),
               max(0.0, rep["k4_drift_ratio"] / (1.02 * max(1e-6, nom["k4_drift_ratio"])) - 1.0), max(0.0, (nom["prod_efficiency"] - 0.005 - rep["prod_efficiency"]) / max(0.1, nom["prod_efficiency"])))
        pen += sum(80.0 * e + 600.0 * e * e for e in exs)
    return (rep["risk_p999"] + 8.0 * rep["k1_max_slip"] + 4.0 * rep["k2_stress_p999"] + 20.0 * rep["k3_chattering_rms"] + 4.0 * rep["k4_drift_ratio"] - 6.0 * rep["prod_efficiency"] + pen)


def _decode(base: dict[str, float], z: list[float]) -> dict[str, float]:
    out = dict(base)
    for (k, lo, hi), zi in zip(SUBSPACE, z): out[k] = round(max(lo, min(hi, math.exp(zi))), 9)
    return out

def _qr_basis(vecs: list[list[float]]) -> list[list[float]]:
    q: list[list[float]] = []
    for v in vecs:
        u = list(v)
        for b in q: d = sum(ui * bi for ui, bi in zip(u, b)); u = [ui - d * bi for ui, bi in zip(u, b)]
        nrm = math.sqrt(sum(x * x for x in u))
        if nrm > 1e-9: q.append([x / nrm for x in u])
    return q

def _search(mod: Any, base: dict[str, float], nom_refs: dict[int, dict[str, Any]], seeds: tuple[int, ...], smoke: bool, invert: bool) -> dict[str, float]:
    d, rng = len(SUBSPACE), random.Random(1337 if not invert else 9001)
    z0, lo_z, hi_z = [math.log(base[k]) for k, _, _ in SUBSPACE], [math.log(lo) for _, lo, _ in SUBSPACE], [math.log(hi) for _, _, hi in SUBSPACE]
    nom_l = {s: _loss(nom_refs[s], nom_refs[s]) for s in seeds}
    clamp_z = lambda v: [max(lo_z[i], min(hi_z[i], v[i])) for i in range(d)]
    def eval_z(z: list[float], f_seeds: tuple[int, ...], all_rg: bool = False) -> float:
        js = pack_json(_decode(base, z))
        v = sum(_loss(mod.eval_params_suite(js, s, all_rg or idx == 0), nom_refs[s]) - nom_l[s] for idx, s in enumerate(f_seeds)) / len(f_seeds)
        return (-min(v + 50.0, 500.0)) if invert else v
    mu, best_z, best_l, sens = list(z0), list(z0), eval_z(z0, seeds[:1], False), [0.0] * d
    if not invert:
        for i in range(d):
            for sgn in (-0.04, 0.04):
                zt = list(mu); zt[i] = max(lo_z[i], min(hi_z[i], zt[i] + sgn)); fv = eval_z(zt, (seeds[0],), False); sens[i] = max(sens[i], abs(fv - best_l))
                if fv < best_l - 1e-4: best_l, best_z, mu = fv, list(zt), list(zt)
    act_idx = sorted(range(d), key=lambda i: sens[i], reverse=True)[: (6 if not invert else d)]
    sig, gens, pairs = [0.025 if i in act_idx else 0.0 for i in range(d)], (2 if (smoke or invert) else 4), (2 if (smoke or invert) else 3)
    lam, eta_s = 2 * pairs, (3.0 + math.log(max(2, len(act_idx)))) / (5.0 * math.sqrt(max(2, len(act_idx))))
    u_raw = [max(0.0, math.log(lam / 2.0 + 1.0) - math.log(i + 1.0)) for i in range(lam)]; u_w = [u / sum(u_raw) - 1.0 / lam for u in u_raw]
    for g in range(gens):
        f_seeds = (seeds[0], seeds[1 + g % (len(seeds) - 1)]) if not smoke else (seeds[0],); pop: list[tuple[float, list[float], list[float]]] = []
        for _ in range(pairs):
            eps = [rng.gauss(0.0, 1.0) if i in act_idx else 0.0 for i in range(d)]
            for sgn in (1.0, -1.0): se = [sgn * e for e in eps]; zc = clamp_z([mu[i] + sig[i] * se[i] for i in range(d)]); pop.append((eval_z(zc, f_seeds), se, zc))
        pop.sort(key=lambda t: t[0])
        if pop[0][0] < best_l: best_l, best_z = pop[0][0], list(pop[0][2])
        for i in act_idx:
            g_mu = sum(u_w[k] * pop[k][1][i] for k in range(lam)); g_s = sum(u_w[k] * (pop[k][1][i] ** 2 - 1.0) for k in range(lam))
            mu[i] = max(lo_z[i], min(hi_z[i], mu[i] + 0.5 * sig[i] * g_mu)); sig[i] = max(0.008, min(0.08, sig[i] * math.exp(0.5 * eta_s * g_s)))
    if not invert:
        q = _qr_basis([[best_z[i] - z0[i] for i in range(d)], [1.0 if i == act_idx[0] else 0.0 for i in range(d)], [1.0 if i == act_idx[1] else 0.0 for i in range(d)]])[:3]
        nms = (seeds[0], seeds[1])
        simp = [(eval_z(best_z, nms), list(best_z))] + [(eval_z(clamp_z([best_z[i] + 0.02 * b[i] for i in range(d)]), nms), clamp_z([best_z[i] + 0.02 * b[i] for i in range(d)])) for b in q]
        for _ in range(2 if smoke else 4):
            simp.sort(key=lambda t: t[0]); c = [sum(v[1][i] for v in simp[:-1]) / (len(simp) - 1) for i in range(d)]
            zr = clamp_z([2.0 * c[i] - simp[-1][1][i] for i in range(d)]); fr = eval_z(zr, nms)
            if simp[0][0] <= fr < simp[-2][0]: simp[-1] = (fr, zr)
            elif fr < simp[0][0]: ze = clamp_z([c[i] + 1.8 * (zr[i] - c[i]) for i in range(d)]); fe = eval_z(ze, nms); simp[-1] = (fe, ze) if fe < fr else (fr, zr)
            else:
                zc = [0.5 * (c[i] + simp[-1][1][i]) for i in range(d)]; fc = eval_z(zc, nms)
                if fc < simp[-1][0]: simp[-1] = (fc, zc)
                else: simp = [simp[0]] + [(eval_z([0.5 * (simp[0][1][i] + v[1][i]) for i in range(d)], nms), [0.5 * (simp[0][1][i] + v[1][i]) for i in range(d)]) for v in simp[1:]]
        simp.sort(key=lambda t: t[0])
        if eval_z(simp[0][1], seeds, all_rg=True) < eval_z(best_z, seeds, all_rg=True): best_z = simp[0][1]
    return _decode(base, best_z)


def _strictly_better(nom: dict[str, Any], cal: dict[str, Any]) -> bool:
    ok = (cal["passivity_violation"] == 0.0 and not cal["any_nan_inf"] and cal["max_reflux_ulp"] == 0 and cal["k2_stress_p999"] < 1.0 and cal["k1_lead_ms"] >= 5.0 and cal["prod_efficiency"] >= 0.72 and cal["rg_invariance_err"] < 1e-8)
    nr = (cal["risk_p999"] <= nom["risk_p999"] * 1.01 and cal["k1_max_slip"] <= nom["k1_max_slip"] * 1.02 and cal["k2_stress_p999"] <= nom["k2_stress_p999"] * 1.02 and cal["k3_chattering_rms"] <= nom["k3_chattering_rms"] * 1.05 and cal["k4_drift_ratio"] <= nom["k4_drift_ratio"] * 1.02 and cal["prod_efficiency"] >= nom["prod_efficiency"] - 0.005)
    return ok and nr and (_loss(cal, nom) < _loss(nom, nom) - 0.02)


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-leakage RG-regularized SNES + QR-NM CPU calibrator")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "profiles" / "calibrated_m4_v1.json")
    args = ap.parse_args(); t0, mod = time.perf_counter(), _load_pyo3()
    nom_p = {k: float(v) for k, v in mod.nominal_params_dict().items()}
    nom_refs = {s: mod.eval_params_suite(pack_json(nom_p), s, True) for s in TRAIN_SEEDS}
    cal_p, can_p = _search(mod, nom_p, nom_refs, TRAIN_SEEDS, args.smoke, False), _search(mod, nom_p, nom_refs, TRAIN_SEEDS, True, True)
    nom_m4, cal_m4, can_m4 = [mod.eval_params_suite(pack_json(p), 0, True) for p in (nom_p, cal_p, can_p)]
    nom_ho, cal_ho = [mod.eval_params_suite(pack_json(p), 999_001, True) for p in (nom_p, cal_p)]
    canary_blocked = not _strictly_better(nom_m4, can_m4); assert canary_blocked, "Canary unexpectedly passed!"
    improved = _strictly_better(nom_m4, cal_m4) and _strictly_better(nom_ho, cal_ho)
    chosen_p, status = (cal_p, "BLIND_IMPROVEMENT_ACCEPTED") if improved else (nom_p, "NO_BLIND_IMPROVEMENT")
    ctrl, ts0 = mod.PyCoreController.with_params_json(pack_json(chosen_p)), time.perf_counter()
    for _ in range(500): ctrl.step_fast(0.001, [0.0, 0.0], [0.02, 0.0], [0.003, 0.0], [0.02, 0.0], 0.0001, 0.0, 0.75, 0.70, [0.1, 0.0], 25.0, 0.70, [0.1, 0.0], 0.1, 0.05, 1.0, True)
    step_us = (time.perf_counter() - ts0) * 1e6 / 500.0; assert step_us < 1000.0
    ordered = {k: round(float(chosen_p[k]), 9) for k in sorted(chosen_p)}
    prof = {"status": status, "method": "zero_leak_rg_coord_snes_qr_nm_4seed_loro", "canary_blocked": canary_blocked, "zero_posthoc_offset": True,
            "train_seed_offsets": list(TRAIN_SEEDS), "blind_m4_seed_offset": 0, "blind_holdout_seed_offset": 999_001,
            "cpu_step_us": round(step_us, 3), "wall_s": round(time.perf_counter() - t0, 2), "params": ordered, "params_sha256": canonical_sha256(ordered),
            "blind_m4": {"nominal": nom_m4, "calibrated": cal_m4, "inverted_canary": can_m4}, "blind_holdout": {"nominal": nom_ho, "calibrated": cal_ho}}
    args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(prof, indent=2) + "\n", encoding="utf-8")
    print(f"=== ZERO-LEAK RG CALIBRATION ({status}, canary_blocked={canary_blocked}, wall={prof['wall_s']}s, step={step_us:.2f}us) ===")
    for tag, r in (("Nominal(M4)", nom_m4), ("Calib(M4)", cal_m4), ("Canary(M4)", can_m4), ("Nominal(HO)", nom_ho), ("Calib(HO)", cal_ho)):
        print(f"{tag:<12} p99.9={r['risk_p999']:6.3f} K1Slip={r['k1_max_slip']:.4f} Lead={r['k1_lead_ms']:4.1f}ms K2={r['k2_stress_p999']:.4f} K3={r['k3_chattering_rms']:.4f} K4={r['k4_drift_ratio']:.4f} PROD={r['prod_efficiency']:.3f} RG={r['rg_invariance_err']:.2e}")
    print(f"PROFILE_WRITTEN={args.out} SHA256={prof['params_sha256']}"); return 0

if __name__ == "__main__": sys.exit(main())
