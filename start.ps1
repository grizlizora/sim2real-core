# Cross-OS 1-command launcher for sim2real-core (Windows PowerShell, 0% Docker).
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$TargetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $Root "target" }
cargo build --release --manifest-path (Join-Path $Root "Cargo.toml") -p sim2real-cli -p sim2real-ffi
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$Bin = Join-Path $TargetDir "release\sim2real.exe"
if ($args.Count -eq 0) {
    & $Bin bench --suite m4
} else {
    & $Bin @args
}
exit $LASTEXITCODE
