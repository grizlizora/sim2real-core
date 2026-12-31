#!/usr/bin/env bash
# Cross-OS 1-command launcher for sim2real-core (macOS / Linux, 0% Docker).
# Always runs fast incremental release build so source edits are never stale.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
cargo build --release --manifest-path "$ROOT/Cargo.toml" -p sim2real-cli -p sim2real-ffi
BIN="$TARGET_DIR/release/sim2real"
if [ "$#" -eq 0 ]; then
  exec "$BIN" bench --suite m4
else
  exec "$BIN" "$@"
fi
