"""A path as the config file and the Studio write it: under the home folder
with ``~``, as it is elsewhere. Tests compare with this, so they pass when the
temporary folder is inside the home folder too (a TMPDIR set there)."""

from pathlib import Path


def shown(path) -> str:
    path, home = Path(path), Path.home()
    return "~/" + str(path.relative_to(home)) if path.is_relative_to(home) else str(path)
