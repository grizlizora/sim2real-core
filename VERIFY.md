# Reproducible Verification Guide (`VERIFY.md`)

All checks run locally on CPU with zero GPU requirement. Full verified benchmark tables are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), with tracked raw JSON outputs in [`benchmarks/results/`](benchmarks/results/).

## 1. One-Command Verification (`< 60 s`)

```bash
./verify_all.sh
```

## 2. Individual Verification Commands

### Rust Workspace, Clippy & `proptest` Property Suites
```bash
cargo clippy --workspace --release -- -D warnings
cargo build --release --workspace
cargo build --release -p sim2real-py --features extension-module
cargo test --workspace --release
```

Optional transport features (`zenoh` and `grpc` / Tonic HTTP/2):
```bash
cargo test -p sim2real-cli --release --features zenoh --test proto_ext_test
cargo test -p sim2real-cli --release --features grpc --test proto_ext_test
```

### Canonical M4 Benchmark & Parameter Profile Verification
```bash
./target/release/sim2real bench --suite m4
./target/release/sim2real bench --suite m4 --params profiles/calibrated_m4_v1.json
./target/release/sim2real audit
```

### Formal Z3 SMT Proofs (13 Theorems) & Extreme-Scale C FFI Checks
Runs all 13 `unsat` Z3 SMT proofs (`python/formal_invariants.py` + `python/formal_invariants_ext.py`) and live extreme-scale C FFI checks; requires `z3-solver` (`pip install z3-solver` or `uv run --with z3-solver`):
```bash
python3 python/formal_invariants.py
```

### Python PyO3 + ctypes Bridge & Offline Replay Smoke
```bash
python3 python/test_python_bridge.py
python3 python/bench_real_replay.py --smoke
```

### Tier-2 External 3D MuJoCo Benchmark
Requires `mujoco` and `numpy` (fails closed with exit code `2` when `--strict` is passed and `mujoco` is missing):
```bash
uv run --offline --python 3.12 --with mujoco --with numpy python python/bench_mujoco_3d.py --smoke --strict
```

### Tier-3 External Public Real-Robot Tactile Slip Benchmark (`ARQ-CRISP/slip_detection_dataset_2021`)
Requires one-time online fetch into gitignored `data/arq_crisp/` (SHA-256 verified via `manifest.json`) and optional `h5py` (`pip install h5py` or `uv run --with h5py`); fails closed with `EXTERNAL_DATASET_NOT_CACHED` if absent:
```bash
python3 python/fetch_public_datasets.py
python3 python/bench_external_slip.py
```

### First-Principles Zero-Leakage CPU Calibrator
```bash
python3 python/calibrate_first_principles.py --smoke --out /tmp/calibrated_smoke.json
```

### MCP Server Tests
```bash
(cd mcp && npm test)
```
