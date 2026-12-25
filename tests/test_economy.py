"""The opt-in token economy: instructions, shorter command output, and what it leaves alone."""
from __future__ import annotations

from fakes import FakeResponses, call, expected_prompt, load_runtime, make_session, say, transcript
from freehand import session
from freehand.runtime import economy


def outputs(h):
    return [i["output"] for i in transcript(h) if i.get("type") == "function_call_output"]


def run(tmp_path, script, **config):
    srv = FakeResponses(script)
    try:
        h = make_session(tmp_path, srv.url, **config)
        rc = load_runtime(h).Agent(h).run()
        return h, rc, srv.requests
    finally:
        srv.close()


NOISY = (r"printf '\033[31mred\033[0m\n 10%%\r 50%%\r100%%\nsame\nsame\nsame\nsame\nsame\n\n\nend\n'")


def test_economy_shortens_what_the_model_reads_and_keeps_the_whole_output(tmp_path):
    big = "seq -f 'line %g' 1 5000"
    h, _, requests = run(tmp_path, [[call("bash", 1, command=NOISY)], [call("bash", 2, command=big)], [say("ok")]],
                         economy=True)
    noisy, cut = outputs(h)
    assert noisy.startswith("red\n100% …[2 earlier states of this line]…\n"
                            "same\n…[the line above 4 more times]…\n\n\nend\n[exit 0")
    assert len(cut) < economy.MAX_CHARS + 300 and cut.startswith("line 1\n") and "line 5000\n[exit 0" in cut
    saved = sorted((h / "log" / "outputs").iterdir())
    assert str(saved[1]) in cut and "line 2500\n" in saved[1].read_text() and "\x1b[31m" in saved[0].read_text()
    assert requests[0]["instructions"] == expected_prompt(h) + economy.PROMPT


def test_without_economy_nothing_changes(tmp_path):
    h, _, requests = run(tmp_path, [[call("bash", 1, command=NOISY)], [say("ok")]])
    assert outputs(h)[0].startswith("\x1b[31mred\x1b[0m\n 10%\r 50%\r100%\n" + "same\n" * 5 + "\n\nend\n[exit 0")
    assert requests[0]["instructions"] == expected_prompt(h)


def test_interactive_economy_leaves_progress_updates_off_unless_asked_for(tmp_path):
    session.save_setting("economy", True)
    assert session.new_config(tmp_path, interactive=True)["progress_updates"] is False
    session.save_setting("progress_updates", True)
    config = session.new_config(tmp_path, interactive=True)
    assert config["progress_updates"] is True and config["economy"] is True
