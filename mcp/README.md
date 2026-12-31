# sim2real-core MCP Server (`mcp/`)

Model Context Protocol (MCP) wrapper exposing deterministic `sim2real` CLI commands over **stdio** (default) and **Streamable HTTP** (`--http [port]`, `POST /mcp`, max `1 MiB` request body).

## Prerequisites

- Built release binary at `../target/release/sim2real`:
  ```bash
  cargo build --release --bin sim2real
  ```
- Node.js `>= 22.6` (uses `--experimental-strip-types`) and `npm`

## Run & Test

```bash
cd mcp
npm test
node --experimental-strip-types src/server.ts                 # stdio mode
node --experimental-strip-types src/server.ts --http 9200     # Streamable HTTP POST /mcp
```

## Exposed Tools (4)

| Tool | Backing CLI Command | Description / Output Fields |
|---|---|---|
| `sim2real_status` | `sim2real audit --json` | Returns binary path, OS/arch, ABI size (`248B`), Fisher leak, Simpson error, RG error, and 10-contact latency |
| `sim2real_bench` | `sim2real bench --suite <suite> --json` | Runs canonical 92-episode M4 benchmark & 7-module ablations; fails closed on unsupported suites |
| `sim2real_step` | `sim2real step --tx <m> --fn <N>` | Executes one 1 kHz step returning `{cmd_force_n, cmd_force_t, chi_precursor, yield_index, abf_index, lex_level, passivity_violation}` |
| `sim2real_audit` | `sim2real audit --json` | Runs live 3D Fisher audit, Simpson energy balance, live passivity, and Buckingham-$\Pi$ RG invariance |

## Scope Boundary

Thin process wrapper around the compiled Rust `sim2real` binary. Performs zero physics in JavaScript and fails closed on non-zero CLI exits or malformed JSON-RPC (`-32600` / `-32700`).
