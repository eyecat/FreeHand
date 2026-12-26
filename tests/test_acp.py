"""ACP is tested through its real stdio entry point, with offline providers and MCP servers."""
from __future__ import annotations

import base64
import json
import os
import queue
import subprocess
import sys
import threading
import time

import pytest

from fakes import FakeResponses, call, say
from freehand import control, export, session
from freehand.runtime.agent import Agent

pytestmark = pytest.mark.skipif(os.name == "nt", reason="ACP is not available on Windows yet")


class Peer:
    def __init__(self):
        env = {k: v for k, v in os.environ.items()
               if not any(s in k for s in ("TOKEN", "API_KEY", "SECRET", "FREEHAND_SESSION"))}
        env["ACP_TEST_KEY"] = "offline-test"
        self.proc = subprocess.Popen([sys.executable, "-m", "freehand", "acp"], env=env,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.inbox = queue.Queue()
        self.seen = []
        self.n = 0
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.proc.stdout:
            try:
                self.inbox.put(json.loads(line))
            except ValueError:
                self.inbox.put({"invalid_stdout": line.decode(errors="replace")})
        self.inbox.put({"eof": True})

    def send(self, method, params=None, *, notification=False):
        self.n += 1
        msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notification:
            msg["id"] = self.n
        self.proc.stdin.write((json.dumps(msg) + "\n").encode())
        self.proc.stdin.flush()
        return self.n

    def until(self, predicate, timeout=15):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            msg = self.inbox.get(timeout=max(.01, deadline - time.monotonic()))
            self.seen.append(msg)
            assert not msg.get("invalid_stdout"), msg
            assert not msg.get("eof"), self.proc.stderr.read().decode()
            if predicate(msg):
                return msg
        raise AssertionError("ACP response did not arrive")

    def response(self, rid):
        return self.until(lambda m: m.get("id") == rid)

    def request(self, method, params=None):
        msg = self.response(self.send(method, params))
        assert "error" not in msg, msg
        return msg["result"]

    def initialize(self):
        return self.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})

    def new(self, cwd, servers=None):
        return self.request("session/new", {"cwd": str(cwd), "mcpServers": servers or []})["sessionId"]

    def prompt(self, sid, text):
        return self.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": text}]})

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
                raise AssertionError("ACP did not stop on EOF")
        err = self.proc.stderr.read().decode()
        assert "Traceback" not in err, err
        assert self.proc.returncode == 0, err


@pytest.fixture
def peers():
    made = []

    def make():
        peer = Peer()
        made.append(peer)
        return peer

    yield make
    for peer in made:
        peer.close()


def configure(srv):
    session.write_settings({"api_base": srv.url, "provider": "openai-responses", "api_key_env": "ACP_TEST_KEY",
                            "model": "offline", "session_titles": "off"})


def updates(peer, kind):
    return [m["params"]["update"] for m in peer.seen if m.get("method") == "session/update"
            and m["params"]["update"]["sessionUpdate"] == kind]


def test_initialize_validation_and_stdout(peers, tmp_path):
    peer = peers()
    early = peer.response(peer.send("session/new", {"cwd": str(tmp_path), "mcpServers": []}))
    assert early["error"]["code"] == -32600
    hello = peer.initialize()
    assert hello["protocolVersion"] == 1
    assert hello["agentCapabilities"]["loadSession"]
    assert hello["agentCapabilities"]["mcpCapabilities"] == {"http": True, "sse": False}
    assert peer.response(peer.send("not/a/method"))["error"]["code"] == -32601
    for params in ({"cwd": ".", "mcpServers": []}, {"cwd": str(tmp_path), "mcpServers": [{}]}):
        assert peer.response(peer.send("session/new", params))["error"]["code"] == -32602
    sid = peer.new(tmp_path)
    assert (session.sessions_dir() / sid / "config.json").is_file()
    assert not json.loads((session.sessions_dir() / sid / "config.json").read_text())["project_instructions"]


def test_model_options_and_selection_over_stdio(peers, tmp_path):
    srv = FakeResponses([[say("First")], [say("Second")], [say("Third")]],
                        models=["vendor/quick", "vendor/deep", "vendor/quick"])
    configure(srv)
    defaults = session.settings_path().read_bytes()
    setup = {"cwd": str(tmp_path), "mcpServers": []}
    quick = {"configId": "model", "value": "vendor/quick"}
    deep = {"configId": "model", "type": "id", "value": "vendor/deep"}
    selector = {"id": "model", "name": "Model", "category": "model", "type": "select", "currentValue": "offline",
                "options": [{"value": name, "name": name} for name in ("vendor/quick", "vendor/deep", "offline")]}
    try:
        peer = peers()
        assert peer.initialize()["agentCapabilities"]["sessionCapabilities"]["options"] == {}
        before = list(session.sessions_dir().glob("*/config.json"))
        assert peer.request("session/options", {"cwd": str(tmp_path)}) == {"configOptions": [selector]}
        assert list(session.sessions_dir().glob("*/config.json")) == before
        assert srv.catalog_requests == ["/models"] and not srv.requests
        assert not [msg for msg in peer.seen if msg.get("method") == "session/update"]
        for entries in ([quick, deep], [{"configId": "model", "value": True}], None):
            result = peer.response(peer.send("session/new", {**setup, "configOptions": entries}))
            assert result["error"]["code"] == -32602
        assert list(session.sessions_dir().glob("*/config.json")) == before

        result = peer.request("session/new", {**setup, "configOptions": [quick, {"configId": "extra", "value": "x"}]})
        sid = result["sessionId"]
        installed = {**selector, "currentValue": "vendor/quick"}
        assert result["configOptions"] == [installed]
        assert peer.response(peer.prompt(sid, "first"))["result"]["stopReason"] == "end_turn"
        assert peer.request("session/set_config_option", {"sessionId": sid, **deep}) == {
            "configOptions": [{**selector, "currentValue": "vendor/deep"}]}
        reply = peer.response(peer.send("session/set_config_option", {"sessionId": sid, **quick, "value": "unknown"}))
        assert reply["error"]["code"] == -32602
        assert peer.response(peer.prompt(sid, "second"))["result"]["stopReason"] == "end_turn"
        assert peer.request("session/new", setup)["configOptions"] == [selector]
        peer.close()

        resumed = peers()
        resumed.initialize()
        existing = {"cwd": str(tmp_path), "sessionId": sid}
        result = resumed.request("session/options", existing)
        assert result["configOptions"][0]["currentValue"] == "vendor/deep"
        assert not [msg for msg in resumed.seen if msg.get("method") == "session/update"]
        unknown = resumed.response(resumed.send("session/options", {**existing, "sessionId": "not-found"}))
        assert unknown["error"]["code"] == -32002
        assert resumed.request("session/load", {**setup, **existing}) == result
        assert [u["content"]["text"] for u in updates(resumed, "user_message_chunk")] == ["first", "second"]
        stale = {**quick, "value": "no-longer-offered"}
        assert resumed.request("session/load", {**setup, **existing, "configOptions": [stale]}) == result
        picked = resumed.request("session/load", {**setup, **existing, "configOptions": [quick]})
        assert picked["configOptions"][0]["currentValue"] == "vendor/quick"
        assert resumed.response(resumed.prompt(sid, "third"))["result"]["stopReason"] == "end_turn"
        assert [req["model"] for req in srv.requests] == ["vendor/quick", "vendor/deep", "vendor/quick"]
        assert session.settings_path().read_bytes() == defaults
    finally:
        srv.close()


def test_saved_model_list_and_unavailable_catalog(peers, tmp_path):
    srv = FakeResponses([], models=None)
    configure(srv)
    data = session.read_settings()
    profile = {k: v for k, v in data.items() if k in session.CONNECTION_SETTINGS}
    session.write_settings({**data, "active_connection": "local", "connections": {
        "local": {"name": "Local", "config": profile, "models": ["saved-model"]}}})
    try:
        peer = peers()
        peer.initialize()
        params = {"cwd": str(tmp_path), "mcpServers": []}
        options = peer.request("session/new", params)["configOptions"][0]
        assert [o["value"] for o in options["options"]] == ["saved-model", "offline"]
        assert not srv.catalog_requests
        session.write_settings(data)
        options = peer.request("session/new", params)["configOptions"][0]
        assert options["currentValue"] == "offline"
        assert options["options"] == [{"value": "offline", "name": "offline"}]
        assert srv.catalog_requests == ["/models"]
    finally:
        srv.close()


def test_unconfigured_model_defaults_to_first_available_choice(peers, tmp_path):
    from fake_providers import FakeChat

    srv = FakeChat([{"content": "first"}, {"content": "selected"}])
    profile = {"provider": "openai-chat", "api_base": srv.url, "auth": "none"}
    session.write_settings({**profile, "session_titles": "off", "active_connection": "local", "connections": {
        "local": {"name": "Local", "config": profile, "models": ["small", "big"]}}})
    try:
        peer = peers()
        peer.initialize()
        setup = {"cwd": str(tmp_path), "mcpServers": []}
        preview = peer.request("session/options", {"cwd": str(tmp_path)})
        assert preview["configOptions"][0]["currentValue"] == "small"
        opened = peer.request("session/new", setup)
        sid = opened["sessionId"]
        assert opened["configOptions"] == preview["configOptions"]
        assert json.loads((session.sessions_dir() / sid / "config.json").read_text())["model"] == "small"
        assert peer.response(peer.prompt(sid, "first"))["result"]["stopReason"] == "end_turn"
        initial = [{"configId": "model", "value": "big"}]
        opened = peer.request("session/new", {**setup, "configOptions": initial})
        assert opened["configOptions"][0]["currentValue"] == "big"
        assert peer.response(peer.prompt(opened["sessionId"], "selected"))["result"]["stopReason"] == "end_turn"
        assert [req["model"] for req in srv.requests] == ["small", "big"]
        assert peer.request("session/load", {**setup, "sessionId": sid}) == preview

        session.write_settings(profile)
        assert peer.request("session/options", {"cwd": str(tmp_path)}) == {"configOptions": []}
        assert peer.request("session/new", setup)["configOptions"] == []
    finally:
        srv.close()


def test_saved_models_are_listed_without_credentials(peers, tmp_path):
    profile = {"provider": "openai-responses", "api_base": "https://api.openai.com/v1", "auth": "api_key",
               "api_key_env": "MISSING_ACP_API_KEY", "model": "first"}
    session.write_settings({**profile, "active_connection": "offline", "connections": {
        "offline": {"name": "Offline", "config": profile, "models": ["first", "second"]}}})
    peer = peers()
    peer.initialize()
    opened = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
    assert [entry["value"] for entry in opened["configOptions"][0]["options"]] == ["first", "second"]
    reply = peer.response(peer.prompt(opened["sessionId"], "requires sign-in"))
    assert reply["error"]["code"] == -32000 and "Authentication required" in reply["error"]["message"]


def test_model_switch_requires_reload_after_external_change(peers, tmp_path):
    srv = FakeResponses([], models=["offline", "alternate"])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        ctl = control.Controller(session.sessions_dir() / sid, tmp_path)
        try:
            ctl.configure("model", "alternate")
            pick = {"sessionId": sid, "configId": "model", "value": "offline"}
            reply = peer.response(peer.send("session/set_config_option", pick))
            assert reply["error"]["code"] == -32000 and "reload" in reply["error"]["message"].lower()
            loaded = peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
            assert loaded["configOptions"][0]["currentValue"] == "alternate"
            assert peer.request("session/set_config_option", pick)["configOptions"][0]["currentValue"] == "offline"
        finally:
            ctl.closed = True
            ctl.suggestions.cancel()
    finally:
        srv.close()


def test_select_gateway_model_during_prompt_applies_to_next_turn(peers, tmp_path):
    from fake_providers import FakeAnthropic, text
    entered, release = threading.Event(), threading.Event()

    def held_reply(_):
        entered.set()
        assert release.wait(10)
        return [say("First")]

    claude_model = "claude-opus-5-5"
    srv = FakeResponses([held_reply], models=["offline", claude_model])
    claude = FakeAnthropic([[text("Second")]])
    session.write_settings({"model": "offline", "session_titles": "off", "gateway": {
        "api_base": srv.url + "/v1", "api_key_env": "ACP_TEST_KEY", "anthropic_api_base": claude.url}})
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        first = peer.prompt(sid, "first")
        assert entered.wait(5)
        selected = peer.request("session/set_config_option", {"sessionId": sid, "configId": "model",
                                                              "value": claude_model})
        assert selected["configOptions"][0]["currentValue"] == claude_model
        assert [req["model"] for req in srv.requests] == ["offline"] and not claude.requests
        release.set()
        assert peer.response(first)["result"]["stopReason"] == "end_turn"
        assert peer.response(peer.prompt(sid, "second"))["result"]["stopReason"] == "end_turn"
        assert [req["model"] for req in claude.requests] == [claude_model]
        assert "First" in json.dumps(claude.requests[0]["messages"])
    finally:
        release.set()
        srv.close()
        claude.close()


def test_prompt_bash_stream_and_reload(peers, tmp_path):
    srv = FakeResponses([[call("bash", 1, command="printf acp-demo > result.txt; printf running")],
                         [say("Done ✓")], [say("Resumed")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        assert peer.response(peer.prompt(sid, "write a file"))["result"] == {"stopReason": "end_turn"}
        assert (tmp_path / "result.txt").read_text() == "acp-demo"
        assert "Done ✓" in "".join(u["content"]["text"] for u in updates(peer, "agent_message_chunk"))
        starts = updates(peer, "tool_call")
        ends = updates(peer, "tool_call_update")
        assert starts[0]["kind"] == "execute"
        assert ends[-1]["toolCallId"] == starts[0]["toolCallId"] and ends[-1]["status"] == "completed"
        peer.close()
        resumed = peers()
        resumed.initialize()
        resumed.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert updates(resumed, "user_message_chunk") and updates(resumed, "tool_call")
        assert len(srv.requests) == 2
        assert resumed.response(resumed.prompt(sid, "continue"))["result"]["stopReason"] == "end_turn"
        assert len(srv.requests) == 3
    finally:
        srv.close()


def test_cancel_running_command_and_continue(peers, tmp_path):
    command = "echo $$ > command.pid; printf started; sleep 20; touch should-not-exist"
    srv = FakeResponses([[call("bash", 1, command=command)], [say("Again")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "wait")
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")
        peer.until(lambda m: any(c.get("content", {}).get("text") == "started"
                                 for c in m.get("params", {}).get("update", {}).get("content", [])
                                 if isinstance(c, dict)))
        pid = int((tmp_path / "command.pid").read_text())
        os.kill(pid, 0)
        busy = peer.response(peer.prompt(sid, "must not steer"))
        assert "error" in busy
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert peer.response(rid)["result"] == {"stopReason": "cancelled"}
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert not (tmp_path / "should-not-exist").exists()
        assert peer.response(peer.prompt(sid, "continue"))["result"]["stopReason"] == "end_turn"
    finally:
        srv.close()


def test_session_mcp_stdio_is_real_private_and_literal(peers, tmp_path, monkeypatch):
    import shlex
    from test_mcp import STDIO_SERVER
    script = tmp_path / "mcp.py"
    script.write_text(STDIO_SERVER)
    # The host's literal ${...} must not be expanded using the agent's environment.
    monkeypatch.setenv("LOCAL_VALUE", "must-not-expand")
    command = session.own_command() + ' mcp call host echo ' + shlex.quote('{"text": "from ACP"}')
    srv = FakeResponses([[call("bash", 1, command=command)], [say("Called host")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path, [{"name": "host", "command": sys.executable, "args": [str(script)],
                                   "env": [{"name": "FAKE_TOKEN", "value": "${LOCAL_VALUE}"}]}])
        assert peer.response(peer.prompt(sid, "use host"))["result"]["stopReason"] == "end_turn"
        output = next(i["output"] for i in srv.requests[1]["input"] if i.get("type") == "function_call_output")
        assert "from ACP | roots: -32601 | token: ${LOCAL_VALUE}" in output
        initial = srv.requests[0]["input"][0]["content"][0]["text"]
        assert "\n- host\n" in initial and "FAKE_TOKEN" not in initial
        assert [t["name"] for t in srv.requests[0]["tools"]] == ["bash"]
        directory = session.sessions_dir() / sid
        assert "FAKE_TOKEN" not in (directory / "config.json").read_text()
        assert "FAKE_TOKEN" not in (directory / ".state/acp-mcp.json").read_text()
        assert "mcp_servers" not in session.load_settings()
        peer.close()
        env = {**os.environ, "FREEHAND_SESSION": str(directory)}
        result = subprocess.run([sys.executable, "-m", "freehand", "mcp", "tools", "host"],
                                env=env, capture_output=True, timeout=5)
        assert result.returncode == 1 and b"reconnect" in result.stderr
    finally:
        srv.close()


def test_image_and_embedded_context_survive_reload(peers, tmp_path):
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    srv = FakeResponses([[say("Saw context")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        blocks = [{"type": "image", "mimeType": "image/png", "data": png},
                  {"type": "resource", "resource": {"uri": "file:///demo.py", "text": "print('demo')"}},
                  {"type": "resource_link", "uri": "file:///reference.md", "name": "reference"}]
        peer.request("session/prompt", {"sessionId": sid, "prompt": blocks})
        parts = srv.requests[0]["input"][0]["content"]
        assert any(p["type"] == "input_image" for p in parts)
        assert "print('demo')" in parts[0]["text"] and "file:///reference.md" in parts[0]["text"]
        peer.close()
        peer = peers()
        peer.initialize()
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert any(u["content"].get("data") == png for u in updates(peer, "user_message_chunk"))
    finally:
        srv.close()


def test_load_replays_original_images_with_each_message(peers, tmp_path):
    d = session.create(tmp_path, interactive=True)
    agent = Agent(d)
    images = [b"\x89PNG\r\n\x1a\n" + bytes([i]) * 32 for i in range(4)]
    for data in images:
        export.store_image(d, data)
    (d / "images" / "0001.png").unlink()
    agent.journal("user", text="First", images=2, ts=1)
    agent.journal("user", text="Discarded", images=1, ts=1)
    agent.journal("rewind", users=1)
    agent.journal("user", text="Replacement", images=1, ts=1)

    peer = peers()
    peer.initialize()
    peer.request("session/load", {"sessionId": d.name, "cwd": str(tmp_path), "mcpServers": []})
    chunks = [u["content"] for u in updates(peer, "user_message_chunk")]
    assert [c["text"] if c["type"] == "text" else base64.b64decode(c["data"]) for c in chunks] == [
        "First", images[1], "Replacement", images[3]]


def test_load_refreshes_only_session_mcp_names(peers, tmp_path):
    srv = FakeResponses([[say("First")], [say("Second")], [say("Third")]])
    configure(srv)
    before = session.settings_path().read_bytes()
    spec = {"name": "old", "command": sys.executable, "args": ["-c", "pass"], "env": []}
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path, [spec])
        peer.response(peer.prompt(sid, "one"))
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path),
                                      "mcpServers": [{**spec, "name": "new"}]})
        peer.response(peer.prompt(sid, "two"))
        latest = [i for i in srv.requests[1]["input"] if i.get("role") == "user"][-1]["content"][0]["text"]
        assert "\n- new\n" in latest and "\n- old\n" not in latest and latest.endswith("two")
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        peer.response(peer.prompt(sid, "three"))
        latest = [i for i in srv.requests[2]["input"] if i.get("role") == "user"][-1]["content"][0]["text"]
        assert "No MCP servers." in latest and latest.endswith("three")
        assert session.settings_path().read_bytes() == before
    finally:
        srv.close()


def test_load_replays_a_history_longer_than_the_output_queue(peers, tmp_path):
    peer = peers()
    peer.initialize()
    sid = peer.new(tmp_path)
    peer.close()
    turns = 150                      # 300 replayed messages, more than the 128 the output queue holds at once
    with open(session.sessions_dir() / sid / "log" / "journal.jsonl", "a", encoding="utf-8") as f:
        for n in range(turns):
            f.write(json.dumps({"kind": "user", "text": f"question {n}"}) + "\n")
            f.write(json.dumps({"kind": "assistant", "text": f"answer {n}"}) + "\n")
    resumed = peers()
    resumed.initialize()
    assert resumed.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})["configOptions"]
    asked = [u["content"]["text"] for u in updates(resumed, "user_message_chunk")]
    answered = [u["content"]["text"] for u in updates(resumed, "agent_message_chunk")]
    assert asked == [f"question {n}" for n in range(turns)]
    assert answered == [f"answer {n}" for n in range(turns)]


def test_prompt_rejects_bad_content_and_load_rejects_traversal(peers, tmp_path):
    peer = peers()
    peer.initialize()
    sid = peer.new(tmp_path)
    for blocks in ([], [{"type": "audio", "data": "AA==", "mimeType": "audio/wav"}],
                   [{"type": "image", "data": "not base64", "mimeType": "image/png"}],
                   [{"type": "text", "text": 1}], [{"type": "resource", "resource": {}}]):
        reply = peer.response(peer.send("session/prompt", {"sessionId": sid, "prompt": blocks}))
        assert reply["error"]["code"] == -32602
    for bad in ("../elsewhere", "..", "/tmp", "not-found"):
        reply = peer.response(peer.send("session/load", {"sessionId": bad, "cwd": str(tmp_path), "mcpServers": []}))
        assert reply["error"]["code"] == -32602
    reply = peer.response(peer.send("session/load", {"sessionId": sid, "cwd": "/tmp", "mcpServers": []}))
    assert reply["error"]["code"] == -32602
    assert peer.response(peer.prompt(sid, "no credentials"))["error"]["code"] == -32000


def test_cancel_model_wait_and_stream_then_continue(peers, tmp_path, monkeypatch):
    import fakes
    original = fakes.stream_events
    entered, release = threading.Event(), threading.Event()
    count = 0

    def streaming(resp):
        nonlocal count
        count += 1
        for event in original(resp):
            yield event
            if count == 1 and event["type"] == "response.output_text.delta":
                entered.set()
                release.wait(5)

    monkeypatch.setattr(fakes, "stream_events", streaming)
    srv = FakeResponses([[say("partial")], [say("complete")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "stream")
        assert entered.wait(3)
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("content", {}).get("text") == "partial")
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert peer.response(rid)["result"]["stopReason"] == "cancelled"
        release.set()
        assert peer.response(peer.prompt(sid, "again"))["result"]["stopReason"] == "end_turn"
    finally:
        release.set()
        srv.close()


def test_eof_during_a_command_stops_it(peers, tmp_path):
    srv = FakeResponses([[call("bash", 1, command="sleep 20; touch should-not-exist")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        peer.prompt(sid, "wait")
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")
        peer.close()
        assert not (tmp_path / "should-not-exist").exists()
    finally:
        srv.close()


def test_two_prompts_run_concurrently_with_distinct_cwds_and_mcp(peers, tmp_path):
    from test_acp_mcp import http_server
    barrier = threading.Barrier(2)
    command = session.own_command() + ' mcp call host echo "{}"; pwd > cwd.txt'

    def first(_):
        barrier.wait(4)
        return [call("bash", 1, command=command)]

    left, right = FakeResponses([first, [say("left finished")]]), FakeResponses([first, [say("right finished")]])
    a, b = tmp_path / "left", tmp_path / "right"
    a.mkdir()
    b.mkdir()
    try:
        peer = peers()
        peer.initialize()
        with http_server("left-only") as (spec1, _, _, _), http_server("right-only") as (spec2, _, _, _):
            configure(left)
            sid1 = peer.new(a, [spec1])
            configure(right)
            sid2 = peer.new(b, [spec2])
            r1, r2 = peer.prompt(sid1, "left"), peer.prompt(sid2, "right")
            pending = {r1, r2}
            while pending:
                msg = peer.until(lambda m: m.get("id") in pending)
                assert msg["result"]["stopReason"] == "end_turn"
                pending.remove(msg["id"])
            for provider, word, folder in ((left, "left-only", a), (right, "right-only", b)):
                output = next(i["output"] for i in provider.requests[1]["input"]
                              if i.get("type") == "function_call_output")
                assert word in output
                assert (folder / "cwd.txt").read_text().strip() == str(folder)
            assert {m["params"]["sessionId"] for m in peer.seen if m.get("method") == "session/update"} == {sid1, sid2}
    finally:
        left.close()
        right.close()


def test_bad_json_notifications_and_large_frame(peers):
    peer = peers()
    peer.proc.stdin.write(b'{bad json}\n[]\n')
    peer.proc.stdin.flush()
    assert peer.until(lambda m: m.get("error", {}).get("code") == -32700)["id"] is None
    assert peer.until(lambda m: m.get("error", {}).get("code") == -32600)["id"] is None
    peer.initialize()
    peer.send("unknown/notification", notification=True)
    peer.send("session/cancel", {"sessionId": "not-found"}, notification=True)
    before = len(peer.seen)
    assert peer.response(peer.send("unknown/request"))["error"]["code"] == -32601
    assert len(peer.seen) == before + 1
    peer.proc.stdin.write(b" " * (16 * 1024 * 1024 + 1))
    peer.proc.stdin.flush()
    assert peer.until(lambda m: m.get("error", {}).get("code") == -32600)["id"] is None
    peer.close()


def test_cancel_while_waiting_for_model_response(peers, tmp_path):
    entered, release = threading.Event(), threading.Event()

    def wait(_):
        entered.set()
        release.wait(5)
        return [say("late")]

    srv = FakeResponses([wait, [say("continued")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "wait for model")
        assert entered.wait(3)
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert peer.response(rid)["result"]["stopReason"] == "cancelled"
        release.set()
        assert peer.response(peer.prompt(sid, "continue"))["result"]["stopReason"] == "end_turn"
    finally:
        release.set()
        srv.close()


@pytest.mark.parametrize("method", ["session/options", "session/new", "session/load"])
def test_cancel_prompt_while_model_catalog_is_blocked(peers, tmp_path, monkeypatch, method):
    from fakes import send_json

    prompt_entered, finish_prompt = threading.Event(), threading.Event()
    catalog_entered, finish_catalog = threading.Event(), threading.Event()

    def hold_prompt(_):
        prompt_entered.set()
        finish_prompt.wait(10)
        return [say("late")]

    def hold_catalog(handler):
        catalog_entered.set()
        finish_catalog.wait(10)
        send_json(handler, 200, {"data": [{"id": "offline"}, {"id": "alternate"}]})

    srv = FakeResponses([hold_prompt])
    catalog = FakeResponses([])
    monkeypatch.setattr(catalog.httpd.RequestHandlerClass, "do_GET", hold_catalog)
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "wait for model")
        assert prompt_entered.wait(5)
        configure(catalog)
        params = {"cwd": str(tmp_path), "mcpServers": []}
        if method == "session/load":
            params["sessionId"] = session.create(tmp_path, interactive=True).name
        discovery = peer.send(method, params)
        assert catalog_entered.wait(5)
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        result = peer.until(lambda msg: msg.get("id") in (rid, discovery))
        assert result.get("id") == rid and result["result"] == {"stopReason": "cancelled"}
        finish_catalog.set()
        selector = peer.response(discovery)["result"]["configOptions"][0]
        assert selector["currentValue"] == "offline"
        assert [entry["value"] for entry in selector["options"]] == ["offline", "alternate"]
    finally:
        finish_prompt.set()
        finish_catalog.set()
        srv.close()
        catalog.close()


def test_a_client_that_does_not_read_stdout_cannot_hold_the_agent_open():
    env = {k: v for k, v in os.environ.items()
           if not any(s in k for s in ("TOKEN", "API_KEY", "SECRET", "FREEHAND_SESSION"))}
    proc = subprocess.Popen([sys.executable, "-m", "freehand", "acp"], env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        payload = b'{"jsonrpc":"2.0","id":1,"method":"unknown"}\n' * 2000
        try:
            proc.stdin.write(payload)
            proc.stdin.flush()
        except BrokenPipeError:
            pass
        assert proc.wait(8) == 0
        assert b"Traceback" not in proc.stderr.read()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def test_a_prompt_another_process_took_first_is_reported_as_not_sent(tmp_path):
    import fcntl
    from freehand import acp, control
    srv = FakeResponses([[say("sent the second time")]])
    configure(srv)
    out = []
    server = acp.Server(out.append)

    def ask(rid, method, params):
        server.receive(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}).encode())
        deadline = time.monotonic() + 10
        while not any(m.get("id") == rid for m in out):
            assert time.monotonic() < deadline, "ACP response did not arrive"
            time.sleep(.01)
        return next(m for m in out if m.get("id") == rid)

    try:
        ask(1, "initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = ask(2, "session/new", {"cwd": str(tmp_path), "mcpServers": []})["result"]["sessionId"]
        ctl = server.sessions[sid].ctl
        work = ctl.work

        def taken_first(*args):
            # another Freehand process takes the session after send() found it free and before the turn locks it
            ctl.work = work
            with open(ctl.dir / ".state" / "session.lock", "a+") as elsewhere:
                fcntl.flock(elsewhere, fcntl.LOCK_EX | fcntl.LOCK_NB)
                work(*args)

        ctl.work = taken_first
        prompt = {"sessionId": sid, "prompt": [{"type": "text", "text": "never recorded"}]}
        error = ask(3, "session/prompt", prompt)["error"]
        assert error["code"] == -32000 and "not sent" in error["message"]
        assert not srv.requests
        assert [e for e in control.history(ctl.dir) if e["type"] == "user"] == []
        ctl.worker.join(5)
        assert ask(4, "session/prompt", prompt)["result"] == {"stopReason": "end_turn"}
        assert [e["text"] for e in control.history(ctl.dir) if e["type"] == "user"] == ["never recorded"]
    finally:
        server.close()
        srv.close()


def test_a_sender_waiting_for_room_is_released_when_the_client_stops_reading(monkeypatch):
    from freehand import acp
    read_end, write_end = os.pipe()                    # a client that never reads: the pipe fills, then nothing moves
    monkeypatch.setattr(sys, "stdout", os.fdopen(write_end, "w"))
    monkeypatch.setattr(acp.Stdio, "STALL_S", .3)
    wire = acp.Stdio()
    # far more than the pipe and the queue hold; in a thread, so that a sender left waiting fails the test, not hangs it
    sender = threading.Thread(target=lambda: [wire.send({"n": n, "text": "x" * 1000}) for n in range(1000)],
                              daemon=True)
    try:
        sender.start()
        sender.join(3)
        assert not sender.is_alive() and wire.stopped.is_set()
    finally:
        wire.done.set()
        wire.thread.join(2)
        os.close(read_end)
        sys.stdout.close()


@pytest.mark.parametrize("event", ["retry", "transport_fallback"])
def test_retry_notice_separates_repeated_partial_text_without_echoing_errors(tmp_path, event):
    from types import SimpleNamespace
    from freehand.acp import Conversation
    messages = []
    ctl = SimpleNamespace(dir=tmp_path, listeners=[])
    conv = Conversation(ctl, None, messages.append)
    conv.active = True
    conv.event({"type": "text", "delta": "partial"})
    conv.event({"type": event, "error": "private-provider-credential", "message": "private-provider-credential"})
    conv.event({"type": "text", "delta": "replacement"})
    text = "".join(m["params"]["update"]["content"]["text"] for m in messages)
    assert "retry" in text.lower() and "private-provider-credential" not in text
    assert text.startswith("partial") and text.endswith("replacement")
