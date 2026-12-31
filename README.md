# sim2real-core

[![CI](https://img.shields.io/github/actions/workflow/status/grizlizora/sim2real-core/ci.yml?branch=main&label=CI&logo=githubactions&logoColor=white)](https://github.com/grizlizora/sim2real-core/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/grizlizora/sim2real-core?label=Release&logo=github&logoColor=white)](https://github.com/grizlizora/sim2real-core/releases)
[![1kHz Zero-Heap Rust](https://img.shields.io/badge/1kHz_Zero--Heap_Rust-6.15us_10--contact-2ea44f?logo=rust&logoColor=white)](docs/BENCHMARKS.md)
[![Z3 SMT Proofs](https://img.shields.io/badge/Z3_SMT_Proofs-13%2F13_unsat-1f6feb?logo=z3&logoColor=white)](docs/BENCHMARKS.md)
[![Languages](https://img.shields.io/badge/Rust%20%7C%20Python%20%7C%20C11%20FFI%20%7C%20TS-0d1117?logo=python&logoColor=white)](docs/INTEGRATION.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?logo=opensourceinitiative&logoColor=white)](LICENSE)

**`sim2real-core`** is a deterministic, zero-heap, zero-`unsafe` **1 kHz contact and friction control core** written in Rust (`Copy`, `< 2048 B`) with a Port-Hamiltonian passivity energy tank (`V_pass == 0.0`) and **13 machine-verified Z3 SMT theorems**. It addresses sim-to-real contact friction drops, fragile-object stress limits, viscoelastic creep, and multi-contact load redistribution for robotics control engineers integrating via Rust, C11/C++17 FFI, lock-free SPSC shared memory, PyO3/ctypes, Zenoh/gRPC, or MCP.

![sim2real-core Contact Control & Benchmarks](docs/assets/sim2real-core-control.gif)

## Documentation Index

| Document | Purpose |
|---|---|
| [`VERIFY.md`](VERIFY.md) | 1-command offline CPU verification (`./verify_all.sh`, `< 30 s`) & individual checks |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | Full Tier-1 M4 (92 ep + ablations), 13 Z3 proofs, Tier-2 MuJoCo 3D & calibration tables |
| [`docs/INTEGRATION.md`](docs/INTEGRATION.md) | Rust, C11 FFI, 21.3 KiB SPSC SHM ring, PyO3/ctypes, UDP/HTTP/WS/Zenoh/gRPC & MCP |
| [`docs/FAQ.md`](docs/FAQ.md) | Technical Q&A on passivity, surrogates vs neural RL, offline replay & honest boundaries |
| [`llms.txt`](llms.txt) | Machine-readable project summary, verified metrics & evidence boundaries |
| [`CITATION.cff`](CITATION.cff) / [`codemeta.json`](codemeta.json) / [`.zenodo.json`](.zenodo.json) | Citation, Schema.org metadata & Zenodo archiving |
| [`mcp/README.md`](mcp/README.md) | Headless Node 22+ TypeScript MCP server (stdio + Streamable HTTP) |

## Architecture (Zero-Heap 1 kHz Loop)

```text
Sensor / Tactile (SOT-0..2, 1 kHz)
  -> M1 Tactile Precursor (GL(3) Gram-det + Cattaneo-Mindlin FA-I/FA-II + Hertz exponent)
  -> M2 Joseph-Form Micro-Prober (safe stiffness & fragile ceiling estimation)
  -> M3 Safety & Drift Guard (Fenichel slow-fast + Welford flutter + L0..L4 cascade)
  -> M4 Oustaloup-WLF Viscoelastic Memory (Positive FOH exp_washout + thermal shift)
  -> M5 Contact & Friction (Hertz/ICNN/JKR + Dieterich-Ruina RSF + Moreau-Signorini + Woodbury)
  -> M6 Port-Hamiltonian Energy Tank (exact discrete passivity certification: V_pass == 0.0)
  -> M7/M8 Multi-Contact SoA (6D Caratheodory + Helmholtz-Hodge redistribution, <= 128 contacts)
  -> Outputs: Rust | C11 FFI (152 B) | 21.3 KiB SPSC SHM | PyO3/ctypes | UDP/WS/Zenoh/gRPC | MCP
```

## Quick Start

```bash
# Run full 7-stage offline CPU verification (Rust + M4 + 13 Z3 + Python + MuJoCo 3D + MCP)
./verify_all.sh

# Run canonical 92-episode M4 benchmark with SHA-256 verified parameter profile
./target/release/sim2real bench --suite m4 --params profiles/calibrated_m4_v1.json

# Verify all 13 Z3 SMT formal theorems + live extreme-scale C FFI
python3 python/formal_invariants.py
```

## Verified Highlights (CPU-Only, Zero GPU)

| Suite / Gate | Metric | Verified Result | Artifact |
|---|---|---:|---|
| **Tier-1 M4 (92 ep)** | Tail risk `p99.9` / `K1Lead` / `K2Strs` / `K3Chat` / `K4Drft` / `PROD` | **`2.4029`** / **`16.8 ms`** / **`0.6967`** / **`0.0340`** / **`0.1896`** / **`0.870`** | [`m4_cpu_bench.json`](benchmarks/results/m4_cpu_bench.json) |
| **Passivity & RG** | `V_pass` / `Reflux` / `rho_leak` / `RG_err` / `ablations_ok` | **`0.0`** / **`0 ULP`** / **`1.92e-19`** / **`8.31e-9`** / **`true []`** | [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) |
| **1 kHz CPU Budget** | 10-contact SIMD SoA + Helmholtz-Hodge redistribution | **`5.80–6.34 us`** (`16x` under `100 us`) | [`m4_cpu_bench.json`](benchmarks/results/m4_cpu_bench.json) |
| **Z3 SMT Formal Proofs** | Stability, passivity, complementarity, `AGL(3)`, Hertz, Woodbury | **`13/13 unsat`** (`ffi_extreme_rg_err = 4.09e-16`) | [`formal_invariants.py`](python/formal_invariants.py) |
| **Tier-2 MuJoCo 3D** | Oil-drop `max_slip` / `max_stress` / `chatter` (`det_diff = 0.0`) | **`0.0227`** / **`1.4380`** / **`0.00053`** | [`mujoco_3d_bench.json`](benchmarks/results/mujoco_3d_bench.json) |
| **End-to-End CI Gate** | `./verify_all.sh` (all 7 stages) | **`VERIFY_ALL_PASS` (`~25 s`)** | [`VERIFY.md`](VERIFY.md) |

## 4-Tier Evidence Boundary

| Tier | Environment & Scope | Status | Honest Limits |
|---|---|---|---|
| **Tier 1** | Internal CPU analytical oracle (`92` ep M4, `7` ablations, `proptest`, `13` Z3 SMT theorems, C FFI extreme scales) | **VERIFIED** | Baselines (`DR_Robust_PD`, `RMA_10Hz`, `ASAP_Markov_Delta`) are local analytical surrogates, **not** GPU neural RL policies |
| **Tier 2** | Native 3D MuJoCo `5-geom` peg-in-hole (`PLAIN_TRACKING_OIL` & `NIST_MULTI_STRESS_K1K2K3K4`) | **VERIFIED** | 350-step CPU scenarios against the same local analytical surrogates |
| **Tier 3** | Offline replay (`bench_real_replay.py`, `SOT-0..2`) & external `ARQ-CRISP` (`bench_external_slip.py`) | **SMOKE / FAIL-CLOSED** | Offline logs mark M2 probing `UNVERIFIABLE_OFFLINE`; smoke uses `SYNTHETIC_SMOKE_FIXTURE`; `ARQ-CRISP` requires local fetch (`EXTERNAL_DATASET_NOT_CACHED`) |
| **Tier 4** | Physical robot hardware deployment & trained GPU neural RL policy comparisons | **NOT CLAIMED** | Explicitly out of scope for `v0.1.0`; zero physical hardware claims |

## Design Inspirations & Mathematical Lineage

- **Port-Hamiltonian Energy Tanks:** Discrete passivity certification ensuring bounded active energy injection (`V_pass == 0.0`) across arbitrary contact switching.
- **Cattaneo–Mindlin Partial Slip & `GL(3)` Invariance:** Scale- and cross-talk-invariant tactile slip precursors (`tactile_m1.rs`, `tactile_precursor.rs`) detecting incipient rim slip prior to gross sliding.
- **Dieterich–Ruina Rate-and-State Friction & Moreau–Signorini Complementarity:** Smooth-to-hard homotopy contact transitions (`rsf_friction.rs`, `contact_solver.rs`, `homotopy_m8.rs`) with SPD Woodbury compliance updates.
- **Oustaloup Fractional Viscoelasticity + WLF Thermal Shift:** Positive first-order-hold exponential washout (`oustaloup_wlf.rs`) capturing zero-DC isotropic viscoelastic memory across temperature shifts.
- **6D Carathéodory Reduction & Helmholtz–Hodge Load Redistribution:** Zero-heap multi-contact wrench reduction and capacity-weighted tangential offloading (`topology_m7.rs`, `load_redistribution.rs`).

## References & Primary Literature

- Stramigioli, S., & Duindam, V. — *Port-Hamiltonian modeling and energy-tank passivity control for robotic manipulation*.
- Cattaneo, C. (1938); Mindlin, R. D. (1949) — *Compliance of elastic bodies in contact and partial-slip annulus mechanics*.
- Dieterich, J. H. (1979); Ruina, A. (1983) — *Slip instability and state-variable friction laws*.
- Moreau, J. J. (1988); Acary, V., & Brogliato, B. (2008) — *Numerical methods for nonsmooth dynamical systems (Moreau–Signorini complementarity)*.
- Oustaloup, A. et al. (2000); Williams, M. L., Landel, R. F., & Ferry, J. D. (1955) — *CRONE fractional differentiation approximations and WLF time-temperature superposition*.
- ARQ-CRISP (2021) — [`slip_detection_dataset_2021`](https://github.com/ARQ-CRISP/slip_detection_dataset_2021) (UR5 + EZGripper + 180 Hz 3-axis uSkin, BSD-licensed).

## License & Citation

Released under the **MIT License** — see [`LICENSE`](LICENSE). If you use `sim2real-core` in academic or engineering work, please cite via [`CITATION.cff`](CITATION.cff).
