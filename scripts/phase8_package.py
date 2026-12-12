"""Build dist/artifacts.zip: everything the notebook needs in LOAD mode (data, trained weights, results).

Run from finalproject/:  python3 scripts/phase8_package.py
The zip is byte-for-byte reproducible (sorted entries, fixed timestamps), so its SHA-256 only changes when the
artifacts do. The notebook checks that hash after downloading the zip from the GitHub release.
"""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDED = ["data", "models/phase3", "models/phase5", "results"]
# Must match the `required` list in the notebook's artifacts cell
REQUIRED = ["data", "models/phase3", "models/phase5", "results/results.csv", "results/phase3/runs",
            "results/phase5_frozen_config.json", "results/phase5_checks.json", "results/phase6_profiles.csv"]
FIXED_TIME = (1980, 1, 1, 0, 0, 0)
SKIPPED_NAMES = {".DS_Store"}


def collect_files() -> list[Path]:
    files = []
    for folder in INCLUDED:
        files += [path for path in (ROOT / folder).rglob("*") if path.is_file() and path.name not in SKIPPED_NAMES]
    return sorted(files, key=lambda path: path.relative_to(ROOT).as_posix())


def main() -> None:
    files = collect_files()
    names = [path.relative_to(ROOT).as_posix() for path in files]
    missing = [item for item in REQUIRED if not any(name == item or name.startswith(item + "/") for name in names)]
    if missing:
        raise SystemExit(f"required artifacts missing: {missing}")
    out = ROOT / "dist" / "artifacts.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path, name in zip(files, names):
            info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    (out.parent / "artifacts.sha256").write_text(f"{digest}  artifacts.zip\n")
    print(f"{out}: {len(files)} files, {out.stat().st_size / 1e6:.1f} MB, sha256 {digest}")


if __name__ == "__main__":
    main()
