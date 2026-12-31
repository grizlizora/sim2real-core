"""External Real-Robot Tactile Slip Benchmark: ARQ-CRISP 2021.
Causal initial median per-taxel tare, scale-invariant rim-vs-center contrast, NaN-safe parsing,
per-taxel 2nd-diff FA-II energy, causal lead window, optional --params, & dual shuffle canary."""
from __future__ import annotations

import argparse, csv, importlib, importlib.machinery, importlib.util, json, math, os, platform, random, statistics, sys
from pathlib import Path
from typing import Any
from fetch_public_datasets import DATA_DIR, verify_cache

GRIDS: dict[int, tuple[int, int]] = {18: (3, 6), 16: (4, 4), 24: (4, 6)}
_fin = lambda x: float(x) if math.isfinite(float(x)) else 0.0


def _load_pyo3() -> Any:
    try:
        mod = importlib.import_module("sim2real_core")
        if hasattr(mod, "PyCoreController"): return mod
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


def _auroc(labels: list[int], scores: list[float]) -> float:
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos, n_neg = sum(labels), len(labels) - sum(labels)
    if n_pos == 0 or n_neg == 0: return 0.5
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]: j += 1
        rank_sum += sum(0.5 * (i + 1 + j) for _, lbl in pairs[i:j] if lbl == 1); i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _metrics(labels: list[int], scores: list[float], thresh: float) -> tuple[float, float, float]:
    tp = sum(1 for y, s in zip(labels, scores) if y == 1 and s >= thresh); fp = sum(1 for y, s in zip(labels, scores) if y == 0 and s >= thresh)
    fn = sum(1 for y, s in zip(labels, scores) if y == 1 and s < thresh); tn = sum(1 for y, s in zip(labels, scores) if y == 0 and s < thresh)
    return _auroc(labels, scores), (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn), fp / max(1.0, fp + tn)


def _rim_contrast(rows: list[tuple[float, float, float]]) -> float:
    n_pins = len(rows)
    z_fl = max(1e-6, 0.01 * statistics.median([abs(z) for _, _, z in rows])) if rows else 1e-6
    ratios = [math.hypot(x, y) / max(z_fl, abs(z)) for x, y, z in rows]
    if n_pins in GRIDS:
        nr, nc = GRIDS[n_pins]
        rim = [ratios[r * nc + c] for r in range(nr) for c in range(nc) if r in (0, nr - 1) or c in (0, nc - 1)]
        ctr = [ratios[r * nc + c] for r in range(nr) for c in range(nc) if 0 < r < nr - 1 and 0 < c < nc - 1]
        if rim and ctr:
            rm, cm = sum(rim) / len(rim), sum(ctr) / len(ctr)
            return min(0.98, max(0.0, (rm - 0.5 * cm) / (rm + cm + 1e-6)))
    med_r = statistics.median(ratios) if ratios else 0.0
    return min(0.98, sum(1 for r in ratios if r > 1.25 * med_r + 1e-6) / max(1, n_pins))


def _parse_h5_trials(path: Path, max_trials: int = 0) -> list[tuple[list[tuple[float, float, float, float, float]], list[int]]] | None:
    try: import h5py  # type: ignore[import-not-found]
    except ImportError: return None
    trials: list[tuple[list[tuple[float, float, float, float, float]], list[int]]] = []
    with h5py.File(path, "r") as hf:
        exps: list[str] = []
        hf.visit(lambda name: exps.append(name) if isinstance(hf[name], h5py.Group) and "tactile_data_raw" in hf[name] else None)
        for exp in (sorted(exps) if max_trials <= 0 else sorted(exps)[:max_trials]):
            grp = hf[exp]; raw = grp["tactile_data_raw"][:]
            slips = grp["tactile_slips_label"][:].reshape(-1) if "tactile_slips_label" in grp else [0] * len(raw)
            n = min(len(raw), len(slips))
            if n < 20: continue
            frames = [[(_fin(p[0]), _fin(p[1]), _fin(p[2])) for p in raw[t].reshape(-1, 3)] for t in range(n)]
            npins, tare_frozen, seq, lbls, hist = len(frames[0]), None, [], [], []
            for t in range(n):
                if tare_frozen is None:
                    w = min(t + 1, 15)
                    tare = [tuple(statistics.median(frames[k][p][a] for k in range(w)) for a in range(3)) for p in range(npins)]
                    if t >= 14: tare_frozen = tare
                else: tare = tare_frozen
                cur = [(frames[t][p][0] - tare[p][0], frames[t][p][1] - tare[p][1], frames[t][p][2] - tare[p][2]) for p in range(npins)]
                fx, fy, fz = sum(p[0] for p in cur), sum(p[1] for p in cur), max(1e-6, sum(abs(p[2]) for p in cur))
                hf_e = sum(math.sqrt(sum((cur[p][a] - 2.0 * hist[-1][p][a] + hist[-2][p][a]) ** 2 for a in range(3))) for p in range(npins)) / fz if len(hist) >= 2 else 0.0
                hist.append(cur); seq.append((fz, fx, fy, _rim_contrast(cur), hf_e)); lbls.append(1 if _fin(slips[t]) > 0.5 else 0)
            trials.append((seq, lbls))
    return trials


def _parse_csv_trial(path: Path) -> list[tuple[list[tuple[float, float, float, float, float]], list[int]]]:
    seq, lbls, prev = [], [], None
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for r in csv.DictReader(f):
            nums = [_fin(v) for v in r.values() if v not in (None, "") and v.replace(".", "", 1).replace("-", "", 1).isdigit()]
            if len(nums) >= 3:
                fz, fx, fy = max(1e-6, abs(nums[2])), nums[0], nums[1]
                hf = (math.hypot(fx - prev[0], fy - prev[1]) / fz) if prev else 0.0; prev = (fx, fy)
                seq.append((fz, fx, fy, min(0.95, math.hypot(fx, fy) / max(1e-6, fz * 1.2)), hf))
                lbls.append(1 if "slip" in path.stem.lower() and "no" not in path.stem.lower() else 0)
    return [(seq, lbls)] if len(seq) >= 10 else []


def _score_sequence(mod: Any, seq: list[tuple[float, float, float, float, float]], params_path: Path | None, dt: float = 1.0 / 180.0) -> list[float]:
    ctrl = mod.PyCoreController.with_params_json(str(params_path)) if params_path else mod.PyCoreController(1.0, 0.01, 0.001)
    scores: list[float] = []
    for fz, fx, fy, er, hf in seq:
        _, _, _, chi, _, _, _, pv = ctrl.step_fast(dt, [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], 0.0001, 0.0, max(0.1, fz * 1e-3), fz * 1e-3, [fx * 1e-3, fy * 1e-3], 25.0, fz * 1e-3, [fx * 1e-3, fy * 1e-3], er, hf, 1.0, True)
        assert pv == 0.0; scores.append(float(chi))
    return scores


def main() -> int:
    ap = argparse.ArgumentParser(description="External real-robot slip benchmark (ARQ-CRISP 2021)")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR); ap.add_argument("--max-trials", type=int, default=0); ap.add_argument("--params", type=Path, default=None)
    args = ap.parse_args(); ok, msg = verify_cache(args.data_dir)
    if not ok: print(f"EXTERNAL_DATASET_NOT_CACHED | {msg} | Run: python3 python/fetch_public_datasets.py"); return 2
    mod, manifest = _load_pyo3(), json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    by_obj: dict[str, tuple[list[int], list[float], list[float]]] = {}
    for entry in manifest["files"]:
        fp = args.data_dir / entry["local_name"]
        trials = _parse_h5_trials(fp, args.max_trials) if fp.suffix.lower() == ".h5" else _parse_csv_trial(fp)
        if trials is None: print("MISSING_H5PY_DEPENDENCY | Install h5py to parse .h5 files"); return 2
        for seq, lbls in trials:
            sc, fy = _score_sequence(mod, seq, args.params), next((i for i, y in enumerate(lbls) if y == 1), None)
            ya, sa, ls = by_obj.setdefault(entry["object_group"], ([], [], [])); ya.extend(lbls); sa.extend(sc)
            if fy is not None: fp_i = next((i for i in range(max(0, fy - 90), fy + 1) if sc[i] >= 0.36), None); ls.append(((fy - fp_i) * (1000.0 / 180.0)) if fp_i is not None else 0.0)
    all_y, all_s, all_leads = [y for ys, _, _ in by_obj.values() for y in ys], [s for _, ss, _ in by_obj.values() for s in ss], [l for _, _, ls in by_obj.values() for l in ls]
    if not all_y or sum(all_y) == 0 or sum(all_y) == len(all_y):
        print(f"EXTERNAL_DATASET_DEGENERATE | N={len(all_y)} pos={sum(all_y)}"); return 2
    auroc_zs, f1_zs, far_zs = _metrics(all_y, all_s, 0.36)
    looo_y, looo_p, c43_p, c43_tr, rng43 = [], [], [], [], random.Random(43)
    for hold, (hy, hs, _) in by_obj.items():
        tr_y, tr_s = [y for k, (ys, _, _) in by_obj.items() if k != hold for y in ys], [s for k, (_, ss, _) in by_obj.items() if k != hold for s in ss]
        th = max((0.05 + 0.05 * i for i in range(16)), key=lambda t: _metrics(tr_y, tr_s, t)[1]) if tr_y else 0.36
        shuf_tr = list(tr_y); rng43.shuffle(shuf_tr); c43_tr.append(_auroc(shuf_tr, tr_s)) if tr_y else None
        th43 = max((0.05 + 0.05 * i for i in range(16)), key=lambda t: _metrics(shuf_tr, tr_s, t)[1]) if tr_y else 0.36
        looo_y.extend(hy); looo_p.extend(1 if s >= th else 0 for s in hs); c43_p.extend(1 if s >= th43 else 0 for s in hs)
    f1 = lambda ys, ps: (2.0 * sum(1 for y, p in zip(ys, ps) if y and p)) / max(1.0, 2.0 * sum(1 for y, p in zip(ys, ps) if y and p) + sum(1 for y, p in zip(ys, ps) if y != p))
    shuf_y = list(all_y); random.Random(42).shuffle(shuf_y); c42, c43 = _auroc(shuf_y, all_s), sum(c43_tr) / max(1, len(c43_tr))
    if len(all_y) >= 40: assert abs(c42 - 0.5) < 0.15 and abs(c43 - 0.5) < 0.15
    print(f"=== EXTERNAL SLIP BENCHMARK (ARQ-CRISP 2021, objects={len(by_obj)}, N={len(all_y)}, REAL_SENSOR) ===")
    print(f"Zero-Shot: AUROC={auroc_zs:.4f} F1={f1_zs:.4f} FAR={far_zs:.4f} Lead={sum(all_leads)/max(1,len(all_leads)):.1f}ms | LOOO_F1={f1(looo_y,looo_p):.4f} | Canary42={c42:.4f} Canary43_Tr={c43:.4f} Canary43_F1={f1(looo_y,c43_p):.4f}")
    print("EXTERNAL_SLIP_PASS"); return 0

if __name__ == "__main__": sys.exit(main())
