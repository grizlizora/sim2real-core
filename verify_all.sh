#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"

t0=$(python3 -c 'import time; print(time.perf_counter())')

echo "[1/7] Building release workspace & PyO3 extension..."
cargo build --release --workspace >/dev/null
cargo build --release -p sim2real-py --features extension-module >/dev/null

echo "[2/7] Running Rust workspace + proptest_invariants..."
cargo test --workspace --release

echo "[3/7] Running canonical M4 benchmark, audit & SHA-256 profile check..."
"$TARGET_DIR/release/sim2real" audit
"$TARGET_DIR/release/sim2real" bench --suite m4
if [ -f profiles/calibrated_m4_v1.json ]; then
  "$TARGET_DIR/release/sim2real" bench --suite m4 --params profiles/calibrated_m4_v1.json >/dev/null
  echo "PARAMS_PROFILE_VERIFY_PASS | profiles/calibrated_m4_v1.json"
fi

echo "[4/7] Running Z3 SMT formal proofs & extreme-scale FFI..."
python3 python/formal_invariants.py

echo "[5/7] Running Python PyO3/ctypes bridge & replay smoke..."
python3 python/test_python_bridge.py
python3 python/bench_real_replay.py --smoke

echo "[6/7] Running Tier-2 MuJoCo 3D benchmark..."
if command -v uv >/dev/null 2>&1 && uv run --offline --python 3.12 --with mujoco --with numpy python -c "import mujoco, numpy" >/dev/null 2>&1; then
  uv run --offline --python 3.12 --with mujoco --with numpy python python/bench_mujoco_3d.py --smoke --strict
elif python3 -c "import mujoco, numpy" >/dev/null 2>&1; then
  python3 python/bench_mujoco_3d.py --smoke --strict
else
  echo "MUJOCO_3D_NOTICE | Neither uv cached env nor system mujoco found; skipping optional 3D check."
fi

echo "[7/7] Running MCP tests..."
(cd mcp && npm test)

elapsed=$(python3 -c "import time; print(f'{time.perf_counter() - float($t0):.2f}s')")
echo "VERIFY_ALL_PASS | elapsed=$elapsed"
