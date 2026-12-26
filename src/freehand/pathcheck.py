"""The folders on the terminal's PATH that the model's commands do not have.

Commands run in `bash -lc`, and a login profile may set PATH from scratch, as Debian's /etc/profile does. The person is
told which folders are gone and what they can do about it. The model is not, and its commands run as before.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from freehand import session
from freehand.runtime import auth, osutil, shellenv

AT_START = True                 # an interactive session says it by itself (the tests turn this off)
TIMEOUT_S = 10.0                # for the login profile, which can be slow or wait for something
_MARK = "__freehand_path__="


def lost_folders(cwd: Path, policy: dict[str, Any] | None = None) -> list[str] | None:
    """What is on this process's PATH and not on a command's, or None when the login shell does not say."""
    env = shellenv.filter_env(dict(os.environ), policy)
    argv = osutil.bash_argv(osutil.find_bash() or "bash", f"printf '\\n{_MARK}%s\\n' \"$PATH\"", env)
    try:
        # A file, not a pipe: an agent the profile leaves running would keep a pipe open.
        with tempfile.TemporaryFile() as out:
            proc = osutil.popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out,
                                stderr=subprocess.DEVNULL)
            try:
                proc.wait(TIMEOUT_S)
            except subprocess.TimeoutExpired:
                osutil.kill_tree(proc)
                proc.wait()
                return None
            out.seek(0)
            said = out.read().decode("utf-8", "surrogateescape")
    except OSError:
        return None
    paths = [line[len(_MARK):] for line in said.splitlines() if line.startswith(_MARK)]
    if not paths:
        return None
    theirs = paths[-1].split(os.pathsep)
    mine = dict.fromkeys(os.environ.get("PATH", "").split(os.pathsep))
    return [folder for folder in mine if folder and folder not in theirs]


def notice(folders: list[str]) -> str:
    return "\n".join(["The model's commands do not have these folders of your terminal's PATH:",
                      *(f"  {folder}" for folder in folders),
                      "What to do depends on where the tools in them belong:",
                      "  this project   name the tools by their full path in AGENTS.md",
                      "  every project  add to PATH in ~/.bash_profile if it exists, else ~/.profile",
                      "  a container    set PATH in the image, in /etc/profile.d/tools.sh"])


def _told() -> list[str]:
    try:
        told = json.loads(osutil.read_text(auth.home() / "path-notices.json"))
    except (OSError, ValueError):
        return []
    return told if isinstance(told, list) else []


def new_folders(cwd: Path, policy: dict[str, Any] | None = None) -> list[str]:
    """The lost folders the person has not been told about."""
    if osutil.WINDOWS:           # Git Bash keeps the PATH it is given
        return []
    told = _told()
    return [folder for folder in lost_folders(cwd, policy) or [] if folder not in told]


def remember(folders: list[str]) -> None:
    session._atomic_write_json(auth.home() / "path-notices.json", [*_told(), *folders])
