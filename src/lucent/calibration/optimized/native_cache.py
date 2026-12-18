"""Cache native builds, keeping the loaded libraries private to each session."""

import hashlib
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import tempfile
from zipfile import BadZipFile, ZipFile


def _key(names, openmp):
    source = Path(__file__).parent
    cc = shutil.which("cc")
    if not cc:
        raise FileNotFoundError("cc")
    compiler = Path(cc).resolve()
    digest = hashlib.sha256()
    for path in sorted(source.iterdir()):
        if path.suffix in (".c", ".h") or path.name in (
            "__init__.py", "field_kernel.py", "native_cache.py"
        ):
            digest.update(path.name.encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    digest.update(repr((names, openmp, platform.machine(), platform.libc_ver(),
                        str(compiler), compiler.stat().st_mtime_ns)).encode())
    for flag in ("--version", "-dumpmachine"):
        digest.update(subprocess.check_output([cc, flag]))
    return digest.hexdigest()


def _entry(names, openmp):
    custom = os.environ.get("LUCENT_KERNEL_CACHE")
    if custom == "off":
        return None
    if custom:
        # Explicit paths must be private to the user (also on WSL mounts).
        root = Path(custom)
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home()/".cache") / "lucent-kernels"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
        return None
    if not custom and info.st_mode & 0o077:
        return None
    return root / (_key(names, openmp) + ".zip")


def cached_build(directory, names, openmp, build):
    """Publish a complete set atomically. Cache failures allow a local build."""
    try:
        entry = _entry(names, openmp)
    except (OSError, subprocess.SubprocessError):
        entry = None
    if entry is None:
        build()
        return
    files = [name + ".so" for name in names]
    try:
        with ZipFile(entry) as archive:
            # Read only known members. read() verifies the CRC before use.
            data = [archive.read(name) for name in files]
        if all(blob.startswith(b"\x7fELF") for blob in data):
            for name, blob in zip(files, data):
                (directory / name).write_bytes(blob)
            return
    except (OSError, BadZipFile, KeyError, RuntimeError, ValueError):
        pass
    build()
    try:
        with tempfile.TemporaryDirectory(dir=entry.parent) as tmp:
            pending = Path(tmp) / "build.zip"
            with ZipFile(pending, "w") as archive:
                for name in files:
                    archive.write(directory / name, name)
            os.replace(pending, entry)
    except OSError:
        pass
