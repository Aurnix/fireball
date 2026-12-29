"""Download & SHA-256-verify Fireball pinned model weights from GitHub Releases.

Zero external dependencies (Python stdlib only). Reads `models/MANIFEST.json`,
fetches any missing artifacts from their pinned public release URLs, and
verifies exact SHA-256 hashes per FCC 47 CFR 97.309(a)(4).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "models" / "MANIFEST.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_artifacts(manifest: dict) -> list[tuple[Path, str, str]]:
    items: list[tuple[Path, str, str]] = []
    models = manifest.get("models", {})
    for _key, entry in models.items():
        if not isinstance(entry, dict):
            continue
        if entry.get("file") and entry.get("source_url") and entry.get("sha256"):
            items.append((ROOT / entry["file"], entry["source_url"], entry["sha256"]))
        presets = entry.get("presets")
        if isinstance(presets, dict):
            for _pk, pe in presets.items():
                if pe.get("file") and pe.get("source_url") and pe.get("sha256"):
                    items.append((ROOT / pe["file"], pe["source_url"], pe["sha256"]))
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description="Download & verify Fireball INT8 model artifacts")
    parser.add_argument("--check", action="store_true", help="Only verify local files without downloading")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    artifacts = collect_artifacts(manifest)
    ok = True

    for dst, url, expected_sha in artifacts:
        rel = dst.relative_to(ROOT)
        if dst.exists():
            got = sha256_file(dst)
            if got == expected_sha:
                print(f"[ok]       {rel} ({dst.stat().st_size/1024:.1f} KB, sha256={got[:12]}...)")
                continue
            print(f"[mismatch] {rel}: got {got[:12]}..., expected {expected_sha[:12]}...")
            if args.check:
                ok = False
                continue

        if args.check:
            print(f"[missing]  {rel}")
            ok = False
            continue

        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"[download] {url} -> {rel}", flush=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        got = sha256_file(tmp)
        if got != expected_sha:
            tmp.unlink(missing_ok=True)
            print(f"[ERROR]    SHA-256 mismatch for {rel}: got {got}, expected {expected_sha}", file=sys.stderr)
            return 1
        tmp.replace(dst)
        print(f"[verified] {rel} ({dst.stat().st_size/1024:.1f} KB, sha256={got[:12]}...)")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
