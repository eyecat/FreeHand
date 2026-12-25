"""When a run ends by itself: a command that keeps failing the same way, and the cap of an unattended run."""
from __future__ import annotations

import json

import pytest

from fakes import FakeResponses, call, load_runtime, make_session, meta, say, transcript
from freehand import session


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


FAILS = "echo \"1 failed in 0.$RANDOM s at 0x$RANDOM\"; exit 1"


@pytest.mark.parametrize("between", [None, "echo edited"])
def test_the_same_failure_three_times_stops_the_run(tmp_path, between):
    script = []
    for n in range(5):
        script.append([call("bash", 2 * n, command=FAILS)])
        if between:
            script.append([call("bash", 2 * n + 1, command=between)])
    h, _, requests = run(tmp_path, script)
    m = meta(h)
    assert m["status"] == "stopped_same_failure" and "exit 1" in m["finish_summary"]
    assert len(requests) == (5 if between else 3)
    assert len(outputs(h)) == len(requests)                       # every call has its result: the session can go on


@pytest.mark.parametrize("command", [
    "n=$(cat n 2>/dev/null || echo 9); echo $((n-1)) > n; echo \"$n failed\"; exit 1",       # fewer failures each time
    "false",                                                                               # says nothing: a poll
    "echo fine",
])
def test_progress_polls_and_successes_do_not_stop_the_run(tmp_path, command):
    h, rc, _ = run(tmp_path, [[call("bash", n, command=command)] for n in range(5)] + [[say("done")]])
    assert rc == 0 and meta(h)["status"] == "done"


def test_the_failure_stop_can_be_turned_off(tmp_path):
    h, _, _ = run(tmp_path, [[call("bash", n, command=FAILS)] for n in range(5)] + [[say("done")]],
                  max_same_failures=None)
    assert meta(h)["status"] == "done"


def test_unattended_runs_stop_at_100_calls_and_interactive_ones_do_not(tmp_path):
    headless = session.create(tmp_path, interactive=False)
    agent = load_runtime(headless).Agent(headless)
    agent.load_config()
    assert agent.cfg["max_turns"] == 100
    interactive = json.loads((session.create(tmp_path, interactive=True) / "config.json").read_text())
    assert interactive["max_turns"] is None
