"""ACP SDK check. Run with `uv run --no-sync --with agent-client-protocol==1.1.0 python tests/acp_sdk_smoke.py`.

This is deliberately outside pytest collection: the SDK is not a Freehand production or test-suite dependency.
All model requests are sent to the offline fixture in a temporary FREEHAND_HOME.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from pathlib import Path

from acp import PROTOCOL_VERSION, Client, spawn_agent_process
from acp.schema import InitialSessionConfigOption2, TextContentBlock

from fakes import FakeResponses, call, say


class DemoClient(Client):
    def __init__(self):
        self.updates = []
        self.started = asyncio.Event()
        self.replayed = asyncio.Event()

    async def session_update(self, session_id, update, **kwargs):
        self.updates.append(update)
        if update.session_update == "tool_call_update":
            if any(getattr(getattr(item, "content", None), "text", "") == "SDK-running"
                   for item in (update.content or [])):
                self.started.set()
        if update.session_update == "user_message_chunk":
            self.replayed.set()


async def check(root: Path):
    from freehand import session
    os.environ["FREEHAND_HOME"] = str(root / "home")
    work = root / "work"
    work.mkdir()
    srv = FakeResponses([[say("SDK connected")],
                         [call("bash", 1, command="printf SDK-running; sleep 20; touch should-not-exist")],
                         [say("SDK resumed")]], models=["offline", "vendor/alternate"])
    session.write_settings({"api_base": srv.url, "model": "offline", "auth": "none", "session_titles": "off"})
    env = {k: v for k, v in os.environ.items()
           if not any(s in k for s in ("TOKEN", "API_KEY", "SECRET", "FREEHAND_SESSION"))}
    executable = shutil.which("freehand")
    assert executable is not None, "Install Freehand before running the ACP smoke check."
    client = DemoClient()
    try:
        async with spawn_agent_process(client, executable, "acp", env=env) as (agent, _):
            hello = await agent.initialize(protocol_version=PROTOCOL_VERSION)
            assert hello.protocol_version == 1 and hello.agent_capabilities.load_session
            assert hello.agent_capabilities.session_capabilities.options is not None
            preview = (await agent.session_options(cwd=str(work))).config_options[0]
            assert preview.category == "model" and preview.current_value == "offline"
            assert [option.value for option in preview.options] == ["offline", "vendor/alternate"]
            print(f"Model options: {[option.value for option in preview.options]}, current: {preview.current_value}")
            opened = await agent.new_session(cwd=str(work), mcp_servers=[], config_options=[
                InitialSessionConfigOption2(config_id=preview.id, value="vendor/alternate")])
            sid = opened.session_id
            assert opened.config_options[0].current_value == "vendor/alternate"
            reply = await agent.prompt(session_id=sid, prompt=[TextContentBlock(text="Say hello")])
            assert reply.stop_reason == "end_turn"
            switched = await agent.set_config_option(config_id=preview.id, session_id=sid, value="offline")
            assert switched.config_options[0].current_value == "offline"
            pending = asyncio.create_task(agent.prompt(session_id=sid,
                                                       prompt=[TextContentBlock(text="Run a long command")]))
            await asyncio.wait_for(client.started.wait(), 5)
            await agent.cancel(session_id=sid)
            assert (await asyncio.wait_for(pending, 5)).stop_reason == "cancelled"
            assert not (work / "should-not-exist").exists()
        client = DemoClient()
        async with spawn_agent_process(client, executable, "acp", env=env) as (agent, _):
            await agent.initialize(protocol_version=PROTOCOL_VERSION)
            loaded = await agent.load_session(cwd=str(work), session_id=sid, mcp_servers=[])
            assert loaded.config_options[0].current_value == "offline"
            await asyncio.wait_for(client.replayed.wait(), 5)
            reply = await agent.prompt(session_id=sid, prompt=[TextContentBlock(text="Continue")])
            assert reply.stop_reason == "end_turn"
        models = [request["model"] for request in srv.requests]
        assert models == ["vendor/alternate", "offline", "offline"]
        print(f"Provider requests used: {models}")
        print("ACP SDK 1.1.0: initial selection, switch, streaming, cancellation, load and continue passed.")
    finally:
        srv.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="freehand-acp-sdk-") as temp:
        asyncio.run(asyncio.wait_for(check(Path(temp)), 30))
