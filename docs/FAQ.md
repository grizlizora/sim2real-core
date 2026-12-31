# Frequently Asked Questions (`sim2real-core`)

### 1. How does `sim2real-core` compare to Domain Randomization (DR), RMA, ASAP, and GPU-trained neural RL policies?
`sim2real-core` is a deterministic, zero-heap analytical contact-control core (`Rust`, `1 kHz` CPU), not a neural policy. In our Tier-1 92-episode analytical oracle and Tier-2 3D MuJoCo benchmarks, it beats local deterministic analytical surrogates (`DR_Robust_PD`, `RMA_10Hz`, `ASAP_Markov_Delta`) by `1.3x–114x` across slip, contact stress, chatter, and tail risk (`p99.9 = 2.4029` vs `250.8–273.3`, MuJoCo oil-drop `max_slip = 0.0227` vs `0.0557–0.0671`). Those surrogates are **not** trained GPU neural RL policies — direct head-to-head comparisons against GPU-trained RL policies and physical robots are explicitly placed in Tier 4 (out of scope for this CPU release).

### 2. What do the Port-Hamiltonian energy tank (`V_pass == 0.0`) and 13 Z3 SMT theorems formally prove?
Every active tangential command is certified at 1 kHz against a Port-Hamiltonian energy tank (`residual_tank.rs`) and bounded normal-force slew (`step_io.rs`) so net passive energy injection never violates the tank lower bound (`V_pass = 0.0`, `Reflux = 0 ULP`). Thirteen `z3-solver` theorems (`python/formal_invariants.py` + `python/formal_invariants_ext.py`) prove `unsat` (zero counterexamples) for Positive FOH Oustaloup pole stability & DC washout, tank passivity & post-clamp invariants, Jordan Fischer-Burmeister complementarity, Moreau-Yosida adjoint bounds, workless gyroscopic restoring force, `AGL(3)` Gram-determinant invariance, Hertz-Hamilton slew bounds, and Woodbury SPD preservation. Run `python3 python/formal_invariants.py` to verify all 13 locally in `< 1 s`.

### 3. How do I hook `sim2real-core` into a real-time 1 kHz C++ robot controller or MuJoCo simulation?
For C/C++ RTOS or ROS 2 controllers, link `libsim2real_core` via `crates/sim2real-ffi/include/sim2real_core.h` (single-contact `1.21 us/step`, 10-contact SIMD `~6.15 us/step`) or stream through the lock-free 21.3 KiB L1d-resident SPSC shared-memory ring (`include/sim2real_shm.h`). For MuJoCo, Gymnasium, or Isaac pipelines, use `python/sim2real_adapter.py` (`backend="pyo3"` or `"ctypes_ffi"`, parity `< 1e-12`). See [`docs/INTEGRATION.md`](INTEGRATION.md) for copy-paste examples.

### 4. Why does Tier-3 offline replay mark M2 Active Probing as `UNVERIFIABLE_OFFLINE`?
Module M2 (`probing_m2.rs`) injects a bounded micro-probing normal-force dither to estimate contact stiffness in closed loop. An offline pre-recorded log cannot react physically to a controller's live dither force, so any claim of offline M2 stiffness identification would be dishonest. `python/bench_real_replay.py` therefore explicitly tags `M2=UNVERIFIABLE_OFFLINE` and prints `WRENCH=SYNTHETIC_SMOKE_FIXTURE` when running in `--smoke` mode.

### 5. Why does `profiles/calibrated_m4_v1.json` honestly retain `NO_BLIND_IMPROVEMENT`?
Our zero-leakage calibrator (`python/calibrate_first_principles.py`) tunes strictly on separate training seeds (`777001..777004`), blocks inverted canary runs (`canary_blocked = true`), and checks whether tuned parameters improve the untouched blind M4 suite (`seed = 0`) without post-hoc offsets (`zero_posthoc_offset = true`). Because `CalibratedParams::nominal()` already achieves `p99.9 = 2.403`, `RG_err = 8.31e-9` vs `3.059`, `2.61e-8` for the tuned candidate on blind M4, the calibrator fails closed and preserves `nominal()` with verified SHA-256 `019fc5a4c0e1f7f7fc4129b6e3849201a7f33ecb5f6f6af54cd4869939682c10`.

### 6. Can I run the external real-robot tactile slip benchmark (`ARQ-CRISP`)?
Yes. Run `python3 python/fetch_public_datasets.py` to download and SHA-256 verify the BSD-licensed `ARQ-CRISP/slip_detection_dataset_2021` (UR5 + EZGripper + 180 Hz 3-axis uSkin) into gitignored `data/arq_crisp/`, then run `python3 python/bench_external_slip.py`. If the dataset is not cached locally, the benchmark fails closed with exit code `2` (`EXTERNAL_DATASET_NOT_CACHED`) instead of substituting synthetic data.

### 7. What hardware or operating systems are supported?
`sim2real-core` is pure CPU (`Rust` + `C11` + `Python 3.11+` + `Node 22+`) with zero GPU requirement and zero architecture-specific SIMD intrinsics. GitHub Actions CI verifies builds and tests across Linux `x86_64`, Linux `ARM64`, macOS `ARM64`, and Windows `x86_64`.

### 8. What is explicitly NOT claimed in `v0.1.0`?
Physical robot hardware deployment, physical torque/tactile sensor calibration on a live manipulator, and comparisons against GPU-trained neural RL policies are **not** claimed in `v0.1.0`. Every claim is strictly scoped by the 4-Tier Evidence Boundary in [`README.md`](../README.md).
