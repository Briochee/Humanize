"""Locate private data independently of the downloaded source."""

import os
from pathlib import Path
import stat


def project_root(path):
    for directory in (path, *path.parents):
        if (directory / "pyproject.toml").is_file() and (directory / "humanize_engine" / "__main__.py").is_file():
            return directory
    return None


def outside_checkout(path):
    path = Path(path).expanduser().absolute()
    for candidate in {path, path.resolve()}:
        if project_root(candidate) or any((directory / ".git").exists() for directory in (candidate, *candidate.parents)):
            raise ValueError("Store Humanize data outside Git checkouts and the downloaded project.")
    return path


def local_home():
    if os.name == "nt":
        default = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Humanize"
    else:
        default = Path.home() / ".local" / "share" / "humanize"
    return Path(os.environ.get("HUMANIZE_HOME") or default).expanduser()


def check_private(path, *, directory=False):
    info = path.lstat()
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if not expected(info.st_mode):
        raise ValueError("Use a real private directory or database file, without a symbolic link.")
    if not directory and info.st_nlink != 1:
        raise ValueError("Use a private database without hard links.")
    if os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o077):
        mode = "700" if directory else "600"
        raise ValueError(f"Use a path owned by your account with permissions {mode}.")


def prepare_home(path):
    path = outside_checkout(path)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    check_private(path, directory=True)
    return path
