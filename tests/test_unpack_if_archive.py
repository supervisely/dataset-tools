"""unpack_if_archive keeps every tar member inside the extraction folder."""
import importlib.util
import io
import os
import sys
import tarfile
from pathlib import Path

import pytest

# loaded from its file: the dataset_tools package imports every renderer and its dependencies
_spec = importlib.util.spec_from_file_location(
    "dataset_tools_convert", Path(__file__).parents[1] / "dataset_tools" / "convert" / "__init__.py"
)
_convert = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _convert  # supervisely re-imports the modules on the stack by name
_spec.loader.exec_module(_convert)
unpack_if_archive = _convert.unpack_if_archive


def _add(tar, name, type=tarfile.REGTYPE, linkname="", data=b"x"):
    info = tarfile.TarInfo(name)
    info.type, info.linkname = type, linkname
    if type == tarfile.DIRTYPE:
        info.mode = 0o755
    if type == tarfile.REGTYPE:
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    else:
        tar.addfile(info)


def _unpack(tmp_path, *members):
    archive = tmp_path / "in" / "data.tar"
    archive.parent.mkdir()
    with tarfile.open(str(archive), "w") as tar:
        _add(tar, "ds/ann/a.json", data=b"{}")
        for member in members:
            _add(tar, *member)
        _add(tar, "ds/img/a.jpg", data=b"jpg")
    out = unpack_if_archive(str(archive))
    assert out == str(tmp_path / "in" / "data")
    assert (tmp_path / "in" / "data" / "ds" / "ann" / "a.json").read_bytes() == b"{}"
    assert (tmp_path / "in" / "data" / "ds" / "img" / "a.jpg").read_bytes() == b"jpg"
    return tmp_path / "in" / "data"


@pytest.mark.parametrize(
    "member",
    [
        ("../escaped.txt",),
        ("../../escaped.txt",),
        ("ds/../../escaped.txt",),
        ("/tmp/escaped-absolute-member.txt",),
    ],
)
def test_names_leading_outside_are_skipped(tmp_path, member):
    _unpack(tmp_path, member)
    assert not (tmp_path / "in" / "escaped.txt").exists()
    assert not (tmp_path / "escaped.txt").exists()
    assert not os.path.exists("/tmp/escaped-absolute-member.txt")


def test_symlink_then_file_through_it_is_skipped(tmp_path):
    out = _unpack(
        tmp_path,
        ("link", tarfile.SYMTYPE, ".."),
        ("link/escaped.txt",),
    )
    # the symlink is skipped; the file then lands in a plain folder of that name, inside
    assert not os.path.islink(str(out / "link"))
    assert (out / "link" / "escaped.txt").is_file()
    assert not (tmp_path / "in" / "escaped.txt").exists()


def test_hard_link_to_outside_file_is_skipped(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"secret")
    out = _unpack(tmp_path, ("hl", tarfile.LNKTYPE, str(secret)))
    assert not os.path.lexists(str(out / "hl"))
    assert secret.read_bytes() == b"secret"


def test_existing_symlink_in_extraction_folder_is_not_followed(tmp_path):
    out = tmp_path / "in" / "data"
    out.mkdir(parents=True)
    os.symlink(str(tmp_path), str(out / "ds2"))
    archive = tmp_path / "in" / "data.tar"
    with tarfile.open(str(archive), "w") as tar:
        _add(tar, "ds2/escaped.txt")
    unpack_if_archive(str(archive))
    assert not (tmp_path / "escaped.txt").exists()


def test_regular_archive_is_unpacked_as_before(tmp_path):
    out = _unpack(tmp_path, ("ds", tarfile.DIRTYPE), ("./ds/meta.json", tarfile.REGTYPE, "", b"m"))
    assert (out / "ds" / "meta.json").read_bytes() == b"m"
