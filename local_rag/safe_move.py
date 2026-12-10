"""Atomic no-overwrite rename for regular-file organization operations."""
from __future__ import annotations
import ctypes
import errno
import os
import sys
from pathlib import Path


def rename_no_replace(source: Path, destination: Path) -> None:
    """Fail if any destination entry exists, including a dangling symlink.

    Linux uses renameat2(RENAME_NOREPLACE), Windows rename already refuses
    replacement. Other systems reserve the destination using a hard link;
    unlink failure leaves both names intact and raises for explicit recovery.
    Cross-filesystem moves remain unsupported, matching the previous behavior.
    """
    if os.name == 'nt':
        os.rename(source, destination)
        return
    if sys.platform.startswith('linux'):
        libc = ctypes.CDLL(None, use_errno=True)
        function = getattr(libc, 'renameat2', None)
        if function is not None:
            function.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            function.restype = ctypes.c_int
            if function(-100, os.fsencode(source), -100, os.fsencode(destination), 1) == 0:
                return
            error = ctypes.get_errno()
            if error not in {errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP}:
                raise OSError(error, os.strerror(error), str(destination))
    os.link(source, destination, follow_symlinks=False)
    # Never erase the reserved destination on failure: a second actor might
    # have replaced it. Leaving both entries preserves the source bytes.
    os.unlink(source)
