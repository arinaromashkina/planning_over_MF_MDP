"""Compare existing KuaiRec matrices byte-for-byte with the official Zenodo release."""
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile


def digest(handle, algorithm="sha256"):
    result = hashlib.new(algorithm)
    for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
        result.update(block)
    return result.hexdigest()


def main():
    output = Path("outputs/kuai_release")
    output.mkdir(parents=True, exist_ok=True)
    upstream = json.loads(Path("outputs/kuai_upstream_record.json").read_text())
    record = upstream["files"][0]
    destination = output / "KuaiRec.zip"
    if not destination.exists():
        with urllib.request.urlopen("https://zenodo.org/records/18164998/files/KuaiRec.zip?download=1", timeout=120) as response:
            with destination.with_suffix(".part").open("wb") as handle:
                shutil.copyfileobj(response, handle, length=4 * 1024 * 1024)
        destination.with_suffix(".part").replace(destination)
    assert destination.stat().st_size == record["size"]
    with destination.open("rb") as handle:
        assert "md5:" + digest(handle, "md5") == record["checksum"]
    results = []
    with zipfile.ZipFile(destination) as archive:
        for name in ("small_matrix.csv", "big_matrix.csv"):
            members = [p for p in archive.namelist() if p.endswith("/data/" + name)]
            assert len(members) == 1, members
            with archive.open(members[0]) as handle:
                expected = digest(handle)
            local = Path("/root/work/mf-mdp-h6/data/KuaiRec/data") / name
            with local.open("rb") as handle:
                actual = digest(handle)
            assert expected == actual, name
            results.append({"file": name, "sha256": actual, "matches_official_release": True})
    (output / "verification.json").write_text(json.dumps({
        "record": 18164998, "upstream_archive_checksum": record["checksum"],
        "archive_bytes": record["size"], "matrices": results}, indent=2) + "\n")
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
