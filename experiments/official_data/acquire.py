"""Download complete pinned official VK slices and verify upstream LFS hashes."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request


def sha(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--existing", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(args.output).free > sum(r["bytes"] for r in manifest["files"]) * 1.1

    def download(row):
        dest = args.output / row["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size == row["bytes"] and sha(dest) == row["sha256"]:
            return {**row, "status": "verified_existing"}
        if args.existing:
            existing = args.existing / row["path"]
            if existing.exists() and existing.stat().st_size == row["bytes"] and sha(existing) == row["sha256"]:
                shutil.copyfile(existing, dest)
                assert sha(dest) == row["sha256"]
                return {**row, "status": "verified_copy"}
        url = f"https://huggingface.co/datasets/{manifest['repo']}/resolve/{manifest['revision']}/{row['path']}?download=true"
        temporary = dest.with_suffix(dest.suffix + ".part")
        for attempt in range(3):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "MF-MDP-reproduction"})
                with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as handle:
                    shutil.copyfileobj(response, handle, length=4 * 1024 * 1024)
                assert temporary.stat().st_size == row["bytes"], "size mismatch"
                assert sha(temporary) == row["sha256"], "upstream SHA256 mismatch"
                temporary.replace(dest)
                return {**row, "status": "downloaded_and_verified"}
            except Exception as exc:
                # Exception URLs can contain signed redirect credentials: never log them.
                print("retry", row["path"], attempt + 1, type(exc).__name__, getattr(exc, "code", None), flush=True)
                if attempt == 2:
                    raise RuntimeError(f"Download failed: {row['path']}") from None
                time.sleep(2)

    results = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for future in as_completed([executor.submit(download, row) for row in manifest["files"]]):
            row = future.result()
            results.append(row)
            print(len(results), "/", len(manifest["files"]), row["path"], row["status"], flush=True)
    (args.output / "verified_downloads.json").write_text(json.dumps({
        "repo": manifest["repo"], "revision": manifest["revision"],
        "manifest_sha256": sha(args.manifest), "files": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
