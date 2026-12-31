"""Fetch & SHA-256 verify real-robot tactile slip dataset:
ARQ-CRISP/slip_detection_dataset_2021 (UR5 + EZGripper + 3-axis uSkin 180 Hz, BSD-licensed).
Atomic `.h5.part -> .h5` Git LFS download with GitHub LFS Batch API fallback & HDF5 magic check."""
from __future__ import annotations

import argparse, hashlib, http.client, json, os, sys, urllib.error, urllib.request
from pathlib import Path

REPO = "ARQ-CRISP/slip_detection_dataset_2021"
BRANCH = "main"
H5_FILES = (
    ("SpoolSolder", "data/slipDataset_SpoolSolder_tactile.h5"),
    ("brush", "data/slipDataset_brush_tactile.h5"),
    ("screwDriver", "data/slipDataset_screwDriver_tactile.h5"),
)
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "arq_crisp"
UA = {"User-Agent": "sim2real-core-fetch/1.0"}
HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
NET_ERRS = (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, ValueError)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def _http_get(url: str, timeout: float = 30.0) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r: return r.read()


def _parse_lfs_pointer(raw: bytes) -> tuple[str, int] | None:
    txt = raw.decode("utf-8", errors="ignore")
    if "git-lfs.github.com/spec/v1" not in txt: return None
    oid, size = "", 0
    for ln in txt.splitlines():
        if ln.startswith("oid sha256:"): oid = ln.split(":", 1)[1].strip()
        elif ln.startswith("size "): size = int(ln.split()[1])
    return (oid, size) if oid else None


def _lfs_batch_download_spec(oid: str, size: int) -> tuple[str, dict[str, str]] | None:
    url = f"https://github.com/{REPO}.git/info/lfs/objects/batch"
    body = json.dumps({"operation": "download", "transfers": ["basic"], "objects": [{"oid": oid, "size": size}]}).encode()
    hdrs = {**UA, "Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"}
    with urllib.request.urlopen(urllib.request.Request(url, data=body, headers=hdrs, method="POST"), timeout=30.0) as r:
        data = json.loads(r.read().decode("utf-8"))
    dl = (data.get("objects") or [{}])[0].get("actions", {}).get("download")
    return (dl["href"], {**UA, **dl.get("header", {})}) if dl and "href" in dl else None


def _stream_atomic(url: str, hdrs: dict[str, str], dest: Path, expected_sha: str, expected_size: int) -> bool:
    part, h, nbytes = dest.with_name(dest.name + ".part"), hashlib.sha256(), 0
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=hdrs), timeout=90.0) as resp, part.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk: break
                out.write(chunk); h.update(chunk); nbytes += len(chunk)
        if h.hexdigest() == expected_sha and nbytes == expected_size:
            os.replace(part, dest); return True
    except NET_ERRS: pass
    part.unlink(missing_ok=True); return False


def verify_cache(data_dir: Path = DATA_DIR) -> tuple[bool, str]:
    mp = data_dir / "manifest.json"
    if not mp.exists(): return False, f"Missing manifest: {mp}"
    try:
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        files = manifest.get("files", [])
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        return False, f"Corrupt manifest {mp}: {exc}"
    if not isinstance(files, list) or not files: return False, "Empty manifest files list"
    for entry in files:
        if not isinstance(entry, dict) or "local_name" not in entry or "sha256" not in entry:
            return False, "Malformed manifest entry"
        p = data_dir / entry["local_name"]
        if not p.exists(): return False, f"Missing cached file: {p}"
        got = sha256_file(p)
        if got != entry["sha256"]: return False, f"SHA-256 mismatch on {p.name}: expected {entry['sha256']} got {got}"
    return True, f"VERIFIED {len(files)} real ARQ-CRISP files (repo={manifest.get('repo')})"


def fetch_slice(max_files: int = 3, data_dir: Path = DATA_DIR) -> int:
    data_dir.mkdir(parents=True, exist_ok=True); entries = []
    for obj_name, rel in H5_FILES[:max_files]:
        raw_url, media_url = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/{rel}", f"https://media.githubusercontent.com/media/{REPO}/{BRANCH}/{rel}"
        try:
            ptr = _http_get(raw_url, timeout=15.0); lfs, local_name = _parse_lfs_pointer(ptr), Path(rel).name
            dest = data_dir / local_name
            if lfs is not None:
                exp_sha, exp_sz = lfs
                if not (dest.exists() and sha256_file(dest) == exp_sha):
                    ok = _stream_atomic(media_url, UA, dest, exp_sha, exp_sz)
                    if not ok:
                        spec = _lfs_batch_download_spec(exp_sha, exp_sz)
                        ok = _stream_atomic(spec[0], spec[1], dest, exp_sha, exp_sz) if spec else False
                    if not ok: print(f"FETCH_SHA_OR_LFS_FAILED | {local_name}: expected {exp_sha}"); return 2
                got_sha, nbytes = sha256_file(dest), dest.stat().st_size
            else:
                if dest.suffix.lower() == ".h5" and not ptr.startswith(HDF5_MAGIC):
                    print(f"FETCH_INVALID_HDF5_MAGIC | {local_name}"); return 2
                part = dest.with_name(dest.name + ".part"); part.write_bytes(ptr); os.replace(part, dest)
                got_sha, nbytes = sha256_file(dest), len(ptr)
            entries.append({"local_name": local_name, "remote_path": rel, "object_group": obj_name, "bytes": nbytes, "sha256": got_sha})
        except NET_ERRS as exc:
            print(f"FETCH_OFFLINE_OR_UNREACHABLE | {rel}: {exc}"); return 2
    mp_part = data_dir / "manifest.json.part"
    mp_part.write_text(json.dumps({"repo": REPO, "branch": BRANCH, "license": "BSD", "files": entries}, indent=2) + "\n", encoding="utf-8")
    os.replace(mp_part, data_dir / "manifest.json")
    ok, msg = verify_cache(data_dir); print(f"FETCH_OK | {msg}"); return 0 if ok else 2


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch & SHA-256 verify ARQ-CRISP tactile slip dataset")
    ap.add_argument("--verify", action="store_true"); ap.add_argument("--max-files", type=int, default=3); ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args()
    if args.verify: ok, msg = verify_cache(args.data_dir); print(msg); return 0 if ok else 2
    return fetch_slice(max_files=args.max_files, data_dir=args.data_dir)


if __name__ == "__main__": sys.exit(main())
