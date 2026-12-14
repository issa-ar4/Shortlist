import hashlib
import zipfile

import pytest

from shortlist.data import download as dl

RATINGS = "userId,movieId,rating,timestamp\n1,10,4.0,964982703\n2,20,3.5,964981247\n"


@pytest.fixture
def archive(tmp_path):
    """A tiny MovieLens-shaped zip served over file://."""
    src = tmp_path / "remote" / "ml-tiny.zip"
    src.parent.mkdir()
    with zipfile.ZipFile(src, "w") as zf:
        zf.writestr("ml-tiny/ratings.csv", RATINGS)
        zf.writestr("ml-tiny/movies.csv", "movieId,title,genres\n10,A (1999),Drama\n")
    md5 = hashlib.md5(src.read_bytes()).hexdigest()
    (tmp_path / "remote" / "ml-tiny.zip.md5").write_text(f"{md5}  ml-tiny.zip\n")
    return src.as_uri(), md5


def test_download_verifies_and_extracts(archive, tmp_path):
    url, md5 = archive
    dest = tmp_path / "raw" / "ml-tiny.zip"
    assert dl.download(url, dest, md5) == dest
    assert dl.md5_of(dest) == md5
    assert not dest.with_name("ml-tiny.zip.part").exists()
    files = dl.extract(dest, tmp_path / "raw")
    assert {f.name for f in files} == {"ratings.csv", "movies.csv"}
    assert (tmp_path / "raw" / "ml-tiny" / "ratings.csv").read_text() == RATINGS


def test_bad_checksum_leaves_nothing_behind(archive, tmp_path):
    url, _ = archive
    dest = tmp_path / "raw" / "ml-tiny.zip"
    with pytest.raises(dl.ChecksumError):
        dl.download(url, dest, "0" * 32)
    assert not dest.exists()
    assert not dest.with_name("ml-tiny.zip.part").exists()


def test_existing_good_file_is_not_refetched(archive, tmp_path):
    url, md5 = archive
    dest = tmp_path / "raw" / "ml-tiny.zip"
    dl.download(url, dest, md5)
    # Point at a URL that would fail; the cached file must be used instead.
    assert dl.download("file:///nonexistent/ml-tiny.zip", dest, md5) == dest


def test_corrupt_existing_file_is_replaced(archive, tmp_path):
    url, md5 = archive
    dest = tmp_path / "raw" / "ml-tiny.zip"
    dest.parent.mkdir()
    dest.write_bytes(b"truncated")
    dl.download(url, dest, md5)
    assert dl.md5_of(dest) == md5


def test_md5_sidecar(archive):
    url, md5 = archive
    assert dl.fetch_expected_md5(url) == md5
    assert dl.parse_md5_sidecar(md5.upper()) == md5
    with pytest.raises(dl.ChecksumError):
        dl.parse_md5_sidecar("not a hash")


def test_extract_rejects_path_traversal(tmp_path):
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../outside.txt", "x")
    with pytest.raises(ValueError, match="unsafe"):
        dl.extract(evil, tmp_path / "out")
    assert not (tmp_path / "outside.txt").exists()


def test_cli_end_to_end(archive, tmp_path, capsys):
    url, md5 = archive
    out = tmp_path / "cli"
    dl.main(["--url", url, "--out", str(out)])
    assert (out / "ml-tiny" / "movies.csv").exists()
    assert md5 in capsys.readouterr().out
