import os
import tarfile
import zipfile

import tqdm

from supervisely import logger
from supervisely.io.fs import get_file_name_with_ext


def _is_safe_tar_member(member: tarfile.TarInfo, root: str) -> bool:
    """Whether the member is a plain file or folder that stays inside root: no links or
    devices, no absolute names or ".." in them, and no symlink on disk on the way."""
    if not (member.isfile() or member.isdir()):
        return False
    name = member.name.replace("\\", "/")
    if name.startswith("/") or os.path.isabs(name) or os.path.splitdrive(name)[0]:
        return False
    parts = [part for part in name.split("/") if part not in ("", ".")]
    if ".." in parts:
        return False
    path = root
    for part in parts:
        path = os.path.join(path, part)
        if os.path.islink(path):
            return False
    return True


def unpack_if_archive(path: str) -> str:
    if os.path.isdir(path):
        return path

    extraction_path = os.path.splitext(path)[0]

    if zipfile.is_zipfile(path):
        os.makedirs(extraction_path, exist_ok=True)

        with zipfile.ZipFile(path, "r") as zip_ref:
            total_files = len(zip_ref.infolist())

            with tqdm.tqdm(
                desc=f"Unpacking '{get_file_name_with_ext(path)}'",
                total=total_files,
                unit="file",
            ) as pbar:
                for file in zip_ref.infolist():
                    zip_ref.extract(file, extraction_path)
                    pbar.update(1)

            return extraction_path

    if tarfile.is_tarfile(path):
        os.makedirs(extraction_path, exist_ok=True)

        root = os.path.abspath(extraction_path)
        # CPython's "data" filter where the interpreter has it; the member check above is
        # what protects the others (and Pythons whose filter has known bypasses)
        extract_kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        with tarfile.open(path, "r") as tar_ref:
            members = tar_ref.getmembers()

            with tqdm.tqdm(
                desc=f"Unpacking '{get_file_name_with_ext(path)}'",
                total=len(members),
                unit="file",
            ) as pbar:
                for member in members:
                    if not _is_safe_tar_member(member, root):
                        logger.warning(f"Skipping unsafe archive member {member.name!r}")
                    else:
                        try:
                            tar_ref.extract(member, root, **extract_kwargs)
                        except tarfile.TarError as e:  # FilterError is a TarError
                            logger.warning(f"Skipping unsafe archive member {member.name!r}: {e}")
                    pbar.update(1)

            return extraction_path

    return path
