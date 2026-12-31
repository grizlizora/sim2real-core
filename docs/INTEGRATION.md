# Integration Guide (`sim2real-core`)

`sim2real-core` exposes a single zero-heap Rust physics core through five native integration surfaces with bit-exact ABI parity (`152 B #[repr(C)] ControlStepOutput`, `248 B ContactState`).

---

## 1. Rust Core (`sim2real-core` crate)

Use `CoreController` directly in any `1 kHz` hard-real-time Rust loop (`Copy`, `< 2048 B` stack footprint, zero heap allocations, zero `unsafe`):

```rust
use sim2real_core::{ControlStepInput, CoreConfig, CoreController, TactileSample};

let cfg = CoreConfig::nominal(); // Or CoreConfig::with_params(calibrated_params)
let mut ctrl = CoreController::new(cfg);

let inp = ControlStepInput {
    dt: 0.001,
    target_pos_t: [0.003, 0.0],
    target_force_n: 0.75,
    meas_force_n: 0.72,
    indent_n: 0.00012,
    temperature_c: 25.0,
    tactile: TactileSample { c_norm: 0.72, c_shear: [0.10, 0.0], edge_ratio: 0.12, hf_energy: 0.05, lf_energy: 1.0 },
    contact_active: 1,
    ..Default::default()
};

let out = ctrl.step(&inp);
assert_eq!(out.passivity_violation, 0.0);
```

- For multi-contact grasps (`N <= 12` fast stack SoA or `N <= 128` SIMD SoA with 3-pass Helmholtz-Hodge tangential load redistribution), call `ctrl.step_multi_contact(&inputs, &positions_xyz)`.
- Verified parameter profiles can be loaded and SHA-256 checked via `sim2real-cli`'s `params_io::load_verified_params_json("profiles/calibrated_m4_v1.json")`.

---

## 2. C11 / C++17 FFI & Lock-Free SPSC Shared Memory Ring

Build `libsim2real_core` (`cdylib` + `staticlib`):

```bash
cargo build --release -p sim2real-ffi
```

### Direct C11/C++17 FFI (`crates/sim2real-ffi/include/sim2real_core.h`)

```c
#include "sim2real_core.h"

Sim2RealHandle *h = sim2real_core_new(1.0, 0.01, 0.001); // m_ref, l_ref, t_ref
ControlStepInput inp = { .dt = 0.001, .target_force_n = 0.75, .meas_force_n = 0.72, .contact_active = 1 };
ControlStepOutput out = {0};
sim2real_core_step(h, &inp, &out);
// out.cmd_force_n, out.cmd_force_t[2], out.chi_precursor, out.lex_level, out.passivity_violation
sim2real_core_free(h);
```

### Lock-Free SPSC Shared Memory Ring (`include/sim2real_shm.h`)

For zero-copy IPC between a C++ RTOS / ROS 2 controller and `sim2real serve --proto shm` on Linux/macOS (`x86_64` & `ARM64`):
- `Sim2RealShmRing` is `21,824 B` (~21.3 KiB, L1d-resident) with 64-byte cache-line alignment and `Acquire`/`Release` atomic head/tail indices.
- Check C11 header syntax on any host:
  ```bash
  cc -std=c11 -fsyntax-only -I crates/sim2real-ffi/include include/sim2real_shm.h
  ```

---

## 3. Python (`PyO3` & `ctypes` — MuJoCo / Gymnasium / Isaac Pipelines)

Build the native PyO3 wheel or use the zero-build `ctypes` wrapper (`python/sim2real_ctypes.py`) through the unified `python/sim2real_adapter.py`:

```bash
cargo build --release -p sim2real-py --features extension-module
```

```python
from python.sim2real_adapter import Sim2RealAdapter

ctrl = Sim2RealAdapter(backend="pyo3")  # or backend="ctypes_ffi" (parity < 1e-12)
out = ctrl.step({
    "dt": 0.001, "target_pos_t": [0.003, 0.0], "target_force_n": 0.75,
    "meas_force_n": 0.72, "indent_n": 0.00012, "contact_active": 1,
})
print(out["cmd_force_n"], out["chi_precursor"], out["passivity_violation"])
```

- See [`python/bench_mujoco_3d.py`](../python/bench_mujoco_3d.py) for a complete native 3D MuJoCo `5-geom` closed-loop integration example.

---

## 4. CLI & Network Daemon (`sim2real-cli`)

```bash
# Run canonical 92-episode M4 benchmark with SHA-256 verified profile
./target/release/sim2real bench --suite m4 --params profiles/calibrated_m4_v1.json

# Start headless 1 kHz control daemon (UDP + HTTP/WebSocket + SHM)
./target/release/sim2real serve --proto udp,http,ws,shm --port 9100 --rate 1000
```

- **UDP:** Accepts 184 B little-endian binary `ControlStepInput` or CSV packets.
- **HTTP / WebSocket:** `POST /v1/step`, `GET /v1/telemetry`, `GET /v1/bench`, and RFC-6455 WebSocket `WS /v1/stream`.
- **Optional Zenoh & gRPC (Tonic HTTP/2):** Build with `--features zenoh` or `--features grpc`. Both emit the exact 152 B `#[repr(C)] ControlStepOutput` little-endian wire layout (with 188 B ROS 2 CDR-LE input support on Zenoh).

---

## 5. MCP Server (`mcp/`)

Thin headless Node 22+ TypeScript MCP server (stdio + Streamable HTTP) exposing `sim2real_audit`, `sim2real_bench`, and `sim2real_step` for AI agent diagnostics. See [`mcp/README.md`](../mcp/README.md).
