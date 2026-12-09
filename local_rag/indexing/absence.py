"""Confirm that an indexed path is truly gone before soft-deletion.

Incomplete scans, permission gaps, and disconnected volumes must never
look like deletions. Only FileNotFound-style absence is confirmation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AbsenceCheck:
    absent: bool
    reason: str
    # absent=True  → safe to soft-mark missing (confirmed gone)
    # absent=False → keep index row; reason explains why


def _parents_accessible(path: Path) -> AbsenceCheck | None:
    """Return a blocking AbsenceCheck if a parent is inaccessible; else None."""
    # Walk from nearest parent up to root. If any parent cannot be searched,
    # Path.exists() may falsely return False — do not treat as deletion.
    for parent in [path.parent, *path.parents]:
        try:
            if not parent.exists():
                # Entire ancestor missing → child is absent.
                return AbsenceCheck(True, "confirmed_absent")
        except PermissionError:
            return AbsenceCheck(False, "permission_denied")
        except OSError:
            return AbsenceCheck(False, "inaccessible")
        # Need search permission on the directory to trust negative existence.
        try:
            if not os.access(parent, os.X_OK):
                return AbsenceCheck(False, "permission_denied")
        except OSError:
            return AbsenceCheck(False, "inaccessible")
        if parent == parent.parent:
            break
    return None


def confirm_path_absent(path: str | Path) -> AbsenceCheck:
    """Return whether `path` is confirmed absent on this machine."""
    target = Path(path)

    blocked = _parents_accessible(target)
    if blocked is not None:
        # Parent missing ⇒ child confirmed absent; parent blocked ⇒ not absent.
        return blocked

    try:
        # lstat sees the directory entry including broken symlinks.
        target.lstat()
        return AbsenceCheck(False, "exists")
    except FileNotFoundError:
        return AbsenceCheck(True, "confirmed_absent")
    except NotADirectoryError:
        return AbsenceCheck(True, "confirmed_absent")
    except PermissionError:
        return AbsenceCheck(False, "permission_denied")
    except OSError:
        return AbsenceCheck(False, "inaccessible")
