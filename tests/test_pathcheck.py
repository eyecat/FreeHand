"""The notice about folders of the terminal's PATH that the model's commands, run in a login shell, do not have."""
from __future__ import annotations

import json
import os

import pytest

from fakes import FakeResponses, call, say
from repl_driver import Driver, wait_until
from freehand import cli, pathcheck, session

pytestmark = pytest.mark.skipif(os.name == "nt", reason="Git Bash keeps the PATH it is given")


@pytest.fixture
def profile(tmp_path, monkeypatch):
    """Write the login profile of a person whose terminal has /mine/a and /mine/b on PATH."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", "/mine/a:/usr/bin:/mine/b:/bin")
    return lambda text: (home / ".bash_profile").write_text(text + "\n")


def test_the_folders_a_login_profile_drops_are_found(profile, tmp_path):
    profile("echo welcome; PATH=/usr/bin:/bin")
    assert pathcheck.lost_folders(tmp_path) == ["/mine/a", "/mine/b"]
    profile("PATH=/extra:/usr/bin:/bin:/mine/b:/mine/a")          # more folders, or another order, is no loss
    assert pathcheck.lost_folders(tmp_path) == []


def test_a_profile_that_does_not_answer_is_not_reported_as_a_loss(profile, tmp_path, monkeypatch):
    profile("sleep 60")
    monkeypatch.setattr(pathcheck, "TIMEOUT_S", 0.3)
    assert pathcheck.lost_folders(tmp_path) is None
    assert pathcheck.new_folders(tmp_path) == []


def test_a_session_names_each_folder_once_and_never_to_the_model(profile, tmp_path, monkeypatch):
    monkeypatch.setattr(pathcheck, "AT_START", True)
    srv = FakeResponses([[call("bash", 1, command="echo $PATH")], [say("ok")]])
    session.save_setting("auth", "none")
    session.save_setting("api_base", srv.url)
    session.set_trust(tmp_path, True)

    def start(message=None):
        drv = Driver(session.create(tmp_path, interactive=True), tmp_path)
        wait_until(lambda: not drv.app.path_check.is_alive(), what="the check")
        if message:
            drv.turn(message)
        drv.quit()
        return drv.out
    try:
        profile("PATH=/usr/bin:/bin:/mine/b")
        out = start("which PATH?")
        assert out.count("/mine/a\n") == 1 and "AGENTS.md" in out
        sent = json.dumps(srv.requests)
        assert "/mine/a" not in sent and "/usr/bin:/bin:/mine/b" in sent      # the command ran as it always does
        profile("PATH=/usr/bin:/bin")
        out = start()
        assert "/mine/b\n" in out and "/mine/a" not in out                    # only what is new
        assert "/mine/" not in start()
    finally:
        srv.close()


def test_doctor_names_the_folders_every_time_as_a_warning(profile, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    profile("PATH=/usr/bin:/bin")
    pathcheck.remember(["/mine/a", "/mine/b"])
    code = cli.main(["doctor"])
    out = capsys.readouterr().out
    assert "! PATH " in out and "/mine/a\n" in out and "/mine/b\n" in out
    profile("PATH=$PATH:/mine/a:/mine/b")
    assert cli.main(["doctor"]) == code                            # it does not decide the exit code
    assert "✓ PATH " in capsys.readouterr().out
