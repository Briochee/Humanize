"""Manage separate SQLite profiles in one private data directory."""

from contextlib import ExitStack, contextmanager
import errno
import os
import re

from .corpus import Corpus
from .storage import check_private, prepare_home

DEFAULT_PROFILE = "default"
DATABASE_NAME = "voice.sqlite3"
PROFILE_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
DIRECTORY_PREFIX = "profile-"
DATABASE_FILES = (
    DATABASE_NAME + "-journal",
    DATABASE_NAME + "-wal",
    DATABASE_NAME + "-shm",
    DATABASE_NAME + ".pre-v2",
    DATABASE_NAME,
)


def profile_name(value):
    if not isinstance(value, str) or not PROFILE_NAME.fullmatch(value.lower()):
        raise ValueError("Use a profile name of 1–32 letters, numbers, and hyphens, starting with a letter or number.")
    return value.lower()


def exists(path):
    return path.exists() or path.is_symlink()


def database_exists(path):
    try:
        check_private(path)
    except FileNotFoundError:
        return False
    return True


class Profiles:
    def __init__(self, home):
        self.home = prepare_home(home)
        self.directory = self.home / "profiles"

    def profile_home(self, name):
        if name == DEFAULT_PROFILE:
            return self.home
        directory = self.directory / (DIRECTORY_PREFIX + name)
        for path in (self.directory, directory):
            if exists(path):
                check_private(path, directory=True)
        return directory

    @contextmanager
    def lock(self, name, *, exclusive=False):
        # Keep lock files outside the profile directories. Closing a file releases its lock.
        directory = prepare_home(self.home / ".profile-locks")
        path = directory / (DIRECTORY_PREFIX + name + ".lock")
        with self.lock_file(path, name, exclusive=exclusive):
            yield

    @staticmethod
    @contextmanager
    def lock_file(path, name, *, exclusive):
        if exists(path):
            check_private(path)
        descriptor = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(descriptor, msvcrt.LK_NBLCK if exclusive else msvcrt.LK_LOCK, 1)
                else:
                    import fcntl

                    mode = fcntl.LOCK_EX | fcntl.LOCK_NB if exclusive else fcntl.LOCK_SH
                    fcntl.flock(descriptor, mode)
            except OSError as error:
                if error.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                    raise ValueError(f"Profile '{name}' is in use. Stop its service or wait for the operation to finish.") from None
                raise
            yield
        finally:
            os.close(descriptor)

    def names(self):
        names = []
        if database_exists(self.home / DATABASE_NAME):
            names.append(DEFAULT_PROFILE)
        if exists(self.directory):
            check_private(self.directory, directory=True)
            for directory in sorted(self.directory.iterdir()):
                if not directory.name.startswith(DIRECTORY_PREFIX):
                    continue
                name = directory.name.removeprefix(DIRECTORY_PREFIX)
                if name == DEFAULT_PROFILE or not PROFILE_NAME.fullmatch(name):
                    continue
                check_private(directory, directory=True)
                if database_exists(directory / DATABASE_NAME):
                    names.append(name)
        return names

    @contextmanager
    def use(self, name, *, require_existing=False):
        name = profile_name(name)
        with self.lock(name):
            home = self.profile_home(name)
            if not database_exists(home / DATABASE_NAME) and (require_existing or name != DEFAULT_PROFILE):
                raise ValueError(f"Profile '{name}' does not exist. Create it with humanize profile create {name}.")
            yield home

    def create(self, name):
        name = profile_name(name)
        with self.lock(name, exclusive=True):
            home = self.profile_home(name)
            path = home / DATABASE_NAME
            if database_exists(path):
                return {"name": name, "created": False}
            if name != DEFAULT_PROFILE:
                prepare_home(self.directory)
            Corpus(path)
            return {"name": name, "created": True}

    def show(self, name):
        name = profile_name(name)
        with self.use(name, require_existing=True) as home:
            return {"name": name, "profile": Corpus(home / DATABASE_NAME).profile()}

    def delete(self, names):
        names = tuple(dict.fromkeys(profile_name(name) for name in names))
        with ExitStack() as locks:
            for name in sorted(names):
                locks.enter_context(self.lock(name, exclusive=True))
            paths = {}
            for name in names:
                home = self.profile_home(name)
                service_lock = home / "service.lock"
                if os.name == "posix" and exists(service_lock):
                    locks.enter_context(self.lock_file(service_lock, name, exclusive=True))
                if not database_exists(home / DATABASE_NAME):
                    raise ValueError(f"Profile '{name}' does not exist. No profiles were deleted.")
                files = [home / filename for filename in DATABASE_FILES]
                files = [*sorted(home.glob(".migration-*")), *files]
                paths[name] = [path for path in files if exists(path)]
                for path in paths[name]:
                    check_private(path)
            deleted = []
            for name, files in paths.items():
                try:
                    for path in files:
                        path.unlink()
                except OSError as error:
                    detail = f" Already deleted: {', '.join(deleted)}." if deleted else ""
                    raise ValueError(f"Could not finish deleting profile '{name}'.{detail} {error}") from error
                deleted.append(name)
        return {"deleted": deleted}
