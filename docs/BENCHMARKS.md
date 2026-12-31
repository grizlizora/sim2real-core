# Observed CPU Benchmarks & Formal Verification

All metrics below were reproduced locally on CPU (`release` build, `OVERALL VERDICT: PASS`). Local analytical baselines (`DR_Robust_PD`, `RMA_10Hz`, `ASAP_Markov_Delta`) are deterministic analytical surrogates in `sim2real-oracle`, not trained GPU neural RL policies.

- **Tracked Raw JSON Provenance:** [`benchmarks/results/m4_cpu_bench.json`](../benchmarks/results/m4_cpu_bench.json), [`benchmarks/results/mujoco_3d_bench.json`](../benchmarks/results/mujoco_3d_bench.json), and SHA-256 verified [`profiles/calibrated_m4_v1.json`](../profiles/calibrated_m4_v1.json).

## 1. Tier-1 Internal CPU Analytical Oracle (`sim2real bench --suite m4`, 92 Episodes)

| Controller | `p99.9` | `K1Slip` | `K1Lead` | `K2Strs` | `K3Chat` | `K4Drft` | `PROD` | `PROD >= 0.72` | Reflux |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| **`Sim2Real_Core_M5`** | **2.4029** | **0.1549** | **16.8 ms** | **0.6967** | **0.0340** | **0.1896** | **0.870** | **PASS** | 0 |
| `DR_Robust_PD` | 255.8952 | 0.2657 | 3.5 ms | 2.7726 | 1.8951 | 6.3933 | 0.738 | PASS | 0 |
| `RMA_10Hz` | 273.2530 | 0.2587 | 1.2 ms | 2.1689 | 1.8309 | 0.5407 | 0.633 | `< 0.72` | 0 |
| `ASAP_Markov_Delta` | 250.8048 | 4.2435 | 5.2 ms | 2.4860 | 2.0017 | 1.6645 | 0.699 | `< 0.72` | 0 |
| `Ablation_No_M1_Tactile` | 2.6306 | 0.1414 | 0.0 ms | 0.6974 | 0.0341 | 2.8870 | 0.877 | PASS | 0 |
| `Ablation_No_M2_Probing` | 2.6995 | 0.1767 | 13.8 ms | 1.6469 | 0.0556 | 5.6592 | 0.887 | PASS | 0 |
| `Ablation_No_M3_Drift_ABF` | 3.2362 | 0.1222 | 9.8 ms | 0.6999 | 0.0333 | 4.1382 | 0.841 | PASS | 0 |
| `Ablation_No_M4_Oustaloup` | 6.3423 | 0.1279 | 19.2 ms | 0.6966 | 0.0550 | 0.2236 | 0.896 | PASS | 0 |
| `Ablation_No_M5_Solver` | 3.0891 | 0.1225 | 14.0 ms | 0.8301 | 0.0631 | 0.1932 | 0.872 | PASS | 0 |
| `Ablation_No_M6_Tank_Guard` | 4.5664 | 0.2228 | 16.5 ms | 0.6967 | 0.1578 | 0.1312 | 0.862 | PASS | 0 |
| `Ablation_No_M7_M8_TopoHom` | 2.3919 | 0.1369 | 15.8 ms | 0.6967 | 0.0339 | 0.1709 | 0.870 | PASS | 0 |

- **Golden Oracles (ALL PASS):** `V_pass = 0.00e0` (`live = 0.00e0`), `SimpsonErr = 1.38e-13`, `Reflux = 0 ULP`, `NaN = false`, `rho_leak = 1.917e-19` (`< 1e-6`), `ablations_ok = true []`, `det_diff_zero = true`, `RG_err = 8.311e-9` (`< 1e-8`), `10-contact = 5.80–6.34 us` (16x under 100 us 1 kHz budget), `wall = 1.08–1.16 s` (`< 10 s`).

## 2. Formal Verification (13 Z3 SMT Theorems + Rust Suites)

- **`python/formal_invariants.py` + `python/formal_invariants_ext.py` (13/13 `z3-solver` `unsat` + live C FFI):**
  - Core 6 (`formal_invariants.py`): `z3_tustin_pole = unsat`, `z3_tustin_dc = unsat` (Positive FOH `exp_washout`, `tustin_max_pole = 0.9999952565947597`), `z3_tank_passivity = unsat`, `z3_post_clamp = unsat`, `z3_jordan_fb = unsat`, `z3_moreau_yosida = unsat`.
  - Extended 7 (`formal_invariants_ext.py`): `z3_gyro_workless_restoring = unsat`, `z3_agl3_det_mult = unsat`, `z3_agl3_gram_ratio = unsat`, `z3_hertz_slew_bounds = unsat`, `z3_woodbury_denom_spd = unsat`, `z3_woodbury_exact_inv = unsat`, `z3_woodbury_post_clamp_spd = unsat`.
  - Live multi-step C FFI extreme scales `[1e-4 .. 1e4]` + `NaN`/`Inf` recovery: `ffi_extreme_rg_err = 4.088e-16`, `ffi_fisher_leak = 1.917e-19`.
- **Rust Test Suites (`cargo test --workspace --release` + optional transports):**
  - `invariants_test.rs` (7/7 PASS), `load_redistribution_test.rs` (4/4 PASS), `proptest_invariants.rs` (5/5 PASS), `simd_batch_test.rs` (3/3 PASS, `MAX_CONTACTS = 128`), `protocol_test.rs` (2/2 PASS), `shm_test.rs` (2/2 PASS), `proto_ext_test.rs` (`--features zenoh` 1/1 PASS, `--features grpc` 1/1 PASS, exact 152 B `#[repr(C)] ControlStepOutput` layout).

## 3. Tier-2 External 3D MuJoCo Benchmark (`bench_mujoco_3d.py --smoke --strict`, `91.4 ms`, `det_diff = 0.00e+00`)

Raw JSON: [`benchmarks/results/mujoco_3d_bench.json`](../benchmarks/results/mujoco_3d_bench.json).

### A. Plain Tracking + Oil Friction Drop (`350` steps)
| Controller | `max_slip` | `max_stress` | `wall_max` | `mean_err` | `chatter` | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`Sim2Real_Core_M5`** | **0.0227** | **1.4380** | **0.326** | **0.000557** | **0.00053** | Beats all local surrogates on all 5 metrics (`stiff=47998.4`, `mu=0.115`) |
| `DR_Robust_PD` | 0.0671 | 2.5518 | 1.346 | 0.003031 | 0.00153 | Local analytical surrogate |
| `RMA_10Hz` | 0.0594 | 3.0917 | 1.599 | 0.002941 | 0.00208 | Local analytical surrogate |
| `ASAP_Markov_Delta` | 0.0557 | 2.9303 | 1.382 | 0.001822 | 0.00121 | Local analytical surrogate |

### B. NIST-Style Contact-Rich Multi-Stress (`K1/K2/K3/K4`)
| Controller | `max_slip` | `max_stress` | `wall_max` | `mean_err` | `chatter` | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`Sim2Real_Core_M5`** | **0.0357** | **1.4380** | **0.622** | **0.001629** | **0.00033** | Beats all local surrogates on all 5 metrics (`stiff=47833.5`, `mu=0.135`) |
| `DR_Robust_PD` | 0.0538 | 2.9443 | 2.021 | 0.003467 | 0.00108 | Local analytical surrogate |
| `RMA_10Hz` | 0.0605 | 3.7020 | 2.248 | 0.003401 | 0.00133 | Local analytical surrogate |
| `ASAP_Markov_Delta` | 0.0593 | 2.9388 | 2.114 | 0.002157 | 0.00062 | Local analytical surrogate |

## 4. First-Principles Zero-Leakage CPU Calibration (`profiles/calibrated_m4_v1.json`, `15.8 s`, `1.211 us/step`)

| Split / Profile | `p99.9` | `K1Slip` | `K1Lead` | `K2Strs` | `K3Chat` | `K4Drft` | `PROD` | `RG_err` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Nominal(M4)` (blind) | 2.403 | 0.1549 | 16.8 ms | 0.6967 | 0.0342 | 0.1896 | 0.870 | 8.31e-09 |
| `Calib(M4)` (blind) | 3.059 | 0.1749 | 17.5 ms | 0.6991 | 0.0357 | 0.1717 | 0.873 | 2.61e-08 |
| `Canary(M4)` (inverted) | 2.427 | 0.1617 | 17.8 ms | 0.6989 | 0.0356 | 0.2356 | 0.865 | 3.70e-11 |
| `Nominal(HO)` (unseen seeds) | 3.474 | 0.1619 | 18.8 ms | 0.6932 | 0.0683 | 0.1671 | 0.871 | 1.28e-07 |
| `Calib(HO)` (unseen seeds) | 2.461 | 0.1476 | 14.5 ms | 0.6949 | 0.0358 | 0.1990 | 0.873 | 1.45e-09 |

- **Verdict:** `NO_BLIND_IMPROVEMENT` (`canary_blocked = true`, `zero_posthoc_offset = true`, 4-seed LORO `777001..777004`); `nominal()` is honestly retained in [`profiles/calibrated_m4_v1.json`](../profiles/calibrated_m4_v1.json) (`SHA256 = 019fc5a4c0e1f7f7fc4129b6e3849201a7f33ecb5f6f6af54cd4869939682c10`).

## 5. Tier-3 Offline Replay, External Slip & End-to-End `verify_all.sh`

- **`bench_real_replay.py --smoke`:** `REAL_REPLAY_PASS` across `SOT-0`, `SOT-1`, `SOT-2` (`WRENCH=SYNTHETIC_SMOKE_FIXTURE`, `M2=UNVERIFIABLE_OFFLINE`, `V_pass=0.0e+00`).
- **`bench_external_slip.py` (`ARQ-CRISP/slip_detection_dataset_2021`):** Fails closed with exit code `2` (`EXTERNAL_DATASET_NOT_CACHED`) when local `.h5` files are absent from `data/arq_crisp/`.
- **End-to-End Gate (`./verify_all.sh`):** `VERIFY_ALL_PASS | elapsed=25.01s` (full Rust + M4 + Z3 13/13 + Python bridge + Offline replay + 3D MuJoCo + MCP suite on CPU).
