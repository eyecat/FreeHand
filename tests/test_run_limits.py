"""When a run ends by itself: a command that keeps failing the same way, and the cap of an unattended run."""
from __future__ import annotations

import io
import json
import time

import pytest
from rich.console import Console

from fakes import FakeResponses, call, load_runtime, make_session, meta, say, transcript
from freehand import control, session, ui
from freehand.runtime.agent import Agent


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
    h, rc, requests = run(tmp_path, script, max_same_failures=3)
    m = meta(h)
    assert rc == 1 and m["status"] == "stopped_same_failure" and "exit 1" in m["finish_summary"]
    assert len(requests) == (5 if between else 3)
    assert len(outputs(h)) == len(requests)                       # every call has its result: the session can go on


@pytest.mark.parametrize("command", [
    "n=$(cat n 2>/dev/null || echo 9); echo $((n-1)) > n; echo \"$n failed\"; exit 1",       # fewer failures each time
    "false",                                                                               # says nothing: a poll
    "echo fine",
])
def test_progress_polls_and_successes_do_not_stop_the_run(tmp_path, command):
    h, rc, _ = run(tmp_path, [[call("bash", n, command=command)] for n in range(5)] + [[say("done")]],
                   max_same_failures=3)
    assert rc == 0 and meta(h)["status"] == "done"


def test_the_failure_stop_is_off_unless_asked_for(tmp_path):
    h, rc, _ = run(tmp_path, [[call("bash", n, command=FAILS)] for n in range(5)] + [[say("done")]])
    assert rc == 0 and meta(h)["status"] == "done"


def test_output_too_long_to_show_whole_still_counts_as_the_same_failure(tmp_path):
    h, _, _ = run(tmp_path, [[call("bash", n, command="seq 1 20000; exit 1")] for n in range(5)], max_same_failures=3)
    assert meta(h)["status"] == "stopped_same_failure" and len(outputs(h)) == 3


def test_a_message_from_the_person_starts_the_count_again(tmp_path):
    srv = FakeResponses([[call("bash", n, command=FAILS)] for n in range(8)])
    try:
        h = make_session(tmp_path, srv.url, max_same_failures=3)
        agent = Agent(h)
        agent.start()

        def second(_):
            agent.queue_message("It needs a while; keep trying")
            return [call("bash", 1, command=FAILS)]
        srv.script[1] = second
        status, _ = agent.submit("go")
        assert status == "stopped_same_failure" and len(srv.requests) == 5
    finally:
        srv.close()


@pytest.mark.parametrize("limit", [None, 3])
@pytest.mark.parametrize("arguments", ["[]", "null", '{"command": 5}'])
def test_a_bash_call_that_cannot_run_gets_an_error_and_the_run_goes_on(tmp_path, arguments, limit):
    bad = [{**call("bash", n), "arguments": arguments} for n in range(4)]
    h, rc, _ = run(tmp_path, [[item] for item in bad] + [[say("done")]], max_same_failures=limit)
    assert rc == 0 and meta(h)["status"] == "done" and all("nothing was run" in out for out in outputs(h))


def test_a_long_run_of_digits_is_compared_quickly(tmp_path):
    started = time.monotonic()
    run(tmp_path, [[call("bash", 1, command="printf '%039000d' 1; exit 1")], [say("done")]], max_same_failures=3)
    assert time.monotonic() - started < 10


def test_the_failure_stop_is_set_for_new_sessions_and_reported_everywhere(tmp_path):
    session.save_setting("max_same_failures", 3)
    srv = FakeResponses([[call("bash", n, command=FAILS)] for n in range(3)])
    try:
        h = session.create(tmp_path, interactive=True, overrides={"api_base": srv.url, "model": "fake", "auth": "none"})
        rc, summary = ui.run_headless(h, console=Console(file=io.StringIO()), message="go")
    finally:
        srv.close()
    assert rc == 1 and "failed 3 times in a row" in summary
    ends = [e for e in control.history(h) if e["type"] == "turn_end"]              # what a reopened conversation shows
    assert [(e["status"], e["summary"]) for e in ends] == [("stopped_same_failure", summary)]


@pytest.mark.parametrize("bad", [{"economy": "yes"}, {"economy": None}, {"max_same_failures": "three"},
                                 {"max_same_failures": True}, {"max_same_failures": -1}])
def test_a_bad_value_leaves_the_other_settings_in_effect(tmp_path, bad):
    h, rc, requests = run(tmp_path, [[say("done")]], model="my-model", max_turns=7, **bad)
    agent = Agent(h)
    agent.start()
    (key,) = bad
    assert rc == 0 and requests[0]["model"] == "my-model" and agent.cfg["max_turns"] == 7 and not agent.cfg[key]
    assert key in json.dumps(requests[0]["input"])                                  # the model is told which one


def test_unattended_runs_stop_at_150_calls_and_interactive_ones_do_not(tmp_path):
    headless = session.create(tmp_path, interactive=False)
    agent = load_runtime(headless).Agent(headless)
    agent.load_config()
    assert agent.cfg["max_turns"] == 150
    interactive = json.loads((session.create(tmp_path, interactive=True) / "config.json").read_text())
    assert interactive["max_turns"] is None
