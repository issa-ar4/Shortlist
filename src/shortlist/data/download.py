"""Download MovieLens with checksum verification, then unpack it.

Usage::

    python -m shortlist.data.download --out data/raw

The archive is streamed to ``<name>.part`` while its MD5 is computed, checked
against the expected value, and only then renamed into place. A rerun with a
good archive already on disk skips the download.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

MOVIELENS_32M_URL = "https://files.grouplens.org/datasets/movielens/ml-32m.zip"
CHUNK = 1 << 20


class ChecksumError(RuntimeError):
    """The downloaded file does not match the expected checksum."""


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def parse_md5_sidecar(text: str) -> str:
    """Read the hash out of an ``.md5`` file (``<hash>`` or ``<hash>  <name>``)."""
    parts = text.split()
    if not parts or len(parts[0]) != 32:
        raise ChecksumError(f"could not read an MD5 hash from {text[:80]!r}")
    return parts[0].lower()


def fetch_expected_md5(url: str) -> str:
    with urllib.request.urlopen(url + ".md5", timeout=60) as resp:
        return parse_md5_sidecar(resp.read().decode("utf-8", "replace"))


def download(url: str, dest: Path, expected_md5: str) -> Path:
    """Fetch ``url`` to ``dest`` unless a file with the right MD5 is already there."""
    expected_md5 = expected_md5.lower()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and md5_of(dest) == expected_md5:
        return dest
    part = dest.with_name(dest.name + ".part")
    h = hashlib.md5()
    with urllib.request.urlopen(url, timeout=60) as resp, part.open("wb") as out:
        for block in iter(lambda: resp.read(CHUNK), b""):
            h.update(block)
            out.write(block)
    got = h.hexdigest()
    if got != expected_md5:
        part.unlink(missing_ok=True)
        raise ChecksumError(f"{url}: expected md5 {expected_md5}, got {got}")
    part.replace(dest)
    return dest


def extract(archive: Path, out_dir: Path) -> list[Path]:
    """Unzip ``archive`` into ``out_dir``, refusing entries that escape it."""
    out_dir = out_dir.resolve()
    written = []
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            target = (out_dir / info.filename).resolve()
            if not target.is_relative_to(out_dir):
                raise ValueError(f"unsafe path in archive: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)
            written.append(target)
    return written


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default=MOVIELENS_32M_URL)
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    ap.add_argument("--md5", help="expected MD5; by default read from <url>.md5")
    args = ap.parse_args(argv)
    expected = args.md5 or fetch_expected_md5(args.url)
    archive = download(args.url, args.out / Path(args.url).name, expected)
    files = extract(archive, args.out)
    print(f"verified {archive.name} (md5 {expected}), extracted {len(files)} files to {args.out}")


if __name__ == "__main__":
    main()
