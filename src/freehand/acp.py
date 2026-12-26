"""ACP v1 over newline-delimited JSON-RPC on stdio; no changes to the agent's tools or loop."""
from __future__ import annotations

import base64
import binascii
import contextlib
import json
import os
import queue
import re
import select
import signal
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from freehand import __version__, acp_mcp, connections, control, mcp, session, ui
from freehand.runtime import osutil
from freehand.runtime.agent import DEFAULT_CONFIG, SessionBusy, image_part

MAX_BYTES = 16 * 1024 * 1024
SETUP_METHODS = {"session/options", "session/new", "session/load"}
MODEL_ROUTE_KEYS = ("model", "provider", "api_base", "api_key_env", "auth", "gateway", "connection_id", "accounts")


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        self.code, self.message = code, message


def string(obj: dict[str, Any], key: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value or "\x00" in value:
        raise RpcError(-32602, f"{key} must be a nonempty string.")
    return value


def model_choices(cfg: dict[str, Any]) -> list[str]:
    current = cfg.get("model", DEFAULT_CONFIG["model"])
    try:
        offered = connections.saved_models(cfg)
        if offered is None:
            offered = [] if session.credentials_problem(cfg) else ui.models_now(cfg)
    except Exception:
        # A catalog request may fail even when the configured model works. Provider errors may contain secrets.
        offered = []
    ids = (name for name in [*offered, current] if isinstance(name, str) and name and "\0" not in name)
    return list(dict.fromkeys(ids))


def model_options(models: list[str], current: str | None) -> dict[str, Any]:
    if current not in models:
        return {"configOptions": []}
    return {"configOptions": [{"id": "model", "name": "Model", "category": "model", "type": "select",
                               "currentValue": current, "options": [{"value": name, "name": name} for name in models]}]}


def starting_model(cfg: dict[str, Any], models: list[str], requested: str | None = None) -> str | None:
    for candidate in (requested, cfg.get("model", DEFAULT_CONFIG["model"])):
        if candidate in models:
            return candidate
    return next(iter(models), None)


def model_route(cfg: dict[str, Any]) -> tuple[Any, ...]:
    # Match Agent.load_config for old sessions that omit fields the runtime defaults.
    return tuple(cfg.get(key, None if key == "api_key_env" else DEFAULT_CONFIG.get(key)) for key in MODEL_ROUTE_KEYS)


def initial_model(params: dict[str, Any]) -> str | None:
    options = params.get("configOptions", [])
    if not isinstance(options, list):
        raise RpcError(-32602, "configOptions must be an array.")
    seen = set()
    model = None
    for option in options:
        if not isinstance(option, dict):
            raise RpcError(-32602, "Each initial config option must be an object.")
        config_id = string(option, "configId")
        kind, value = option.get("type", "id"), option.get("value")
        expected = bool if kind == "boolean" else str
        if not isinstance(kind, str) or not isinstance(value, expected):
            raise RpcError(-32602, "Config option value does not match its type.")
        if config_id in seen:
            raise RpcError(-32602, "Duplicate configId in configOptions.")
        seen.add(config_id)
        if config_id == "model" and kind != "boolean":
            model = value
    return model


def content(blocks: Any) -> tuple[str, list[tuple[str, bytes]]]:
    if not isinstance(blocks, list) or not blocks:
        raise RpcError(-32602, "prompt must be a nonempty list of content blocks.")
    texts, images = [], []
    for block in blocks:
        if not isinstance(block, dict):
            raise RpcError(-32602, "Content blocks must be objects.")
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise RpcError(-32602, "Text content must be a string.")
            texts.append(text)
        elif kind == "resource_link":
            texts.append(f"{string(block, 'name')}: {string(block, 'uri')}")
        elif kind in ("image", "resource"):
            resource = block if kind == "image" else block.get("resource")
            if not isinstance(resource, dict):
                raise RpcError(-32602, "resource must be an object.")
            label = "image" if kind == "image" else string(resource, "uri")
            if kind == "resource" and isinstance(resource.get("text"), str):
                texts.append(f"{label}:\n{resource['text']}")
                continue
            try:
                data = base64.b64decode(string(resource, "data" if kind == "image" else "blob"), validate=True)
            except (ValueError, binascii.Error):
                raise RpcError(-32602, "Invalid base64 content.") from None
            mime = resource.get("mimeType", "")
            if isinstance(mime, str) and mime.startswith("image/"):
                part = image_part(data)
                if not part or not part["image_url"].startswith(f"data:{mime};"):
                    raise RpcError(-32602, "Unsupported image format or mismatched MIME type.")
                images.append((label, data))
            elif kind == "resource":
                try:
                    texts.append(f"{label}:\n{data.decode('utf-8')}")
                except UnicodeDecodeError:
                    raise RpcError(-32602, "Binary resources other than images are not supported.") from None
            else:
                raise RpcError(-32602, "Image content requires a supported image MIME type.")
        else:
            raise RpcError(-32602, "Unsupported prompt content type.")
    text = "\n\n".join(texts)
    if len(images) > control.IMAGES_MAX or not (text.strip() or images):
        raise RpcError(-32602, "The prompt is empty or contains too many images (maximum 8).")
    return text, images


class Conversation:
    def __init__(self, ctl: control.Controller, broker: acp_mcp.Broker, write: Callable[[dict], None]):
        self.ctl, self.broker, self.write = ctl, broker, write
        self.lock = threading.RLock()
        self.active = False
        self.cancelled = False
        self.cancel_done = threading.Event()
        self.cancel_done.set()
        self.status = "error"
        self.not_sent = False               # the turn ended before the prompt was recorded
        self.models: list[str] = []
        self.next_model: str | None = None
        self.tool: str | None = None
        self.output = ""
        self.finished: threading.Thread | None = None
        ctl.listeners.append(self.event)

    def update(self, **update: Any) -> None:
        self.write({"jsonrpc": "2.0", "method": "session/update",
                    "params": {"sessionId": self.ctl.dir.name, "update": update}})

    def text(self, kind: str, text: str) -> None:
        if text:
            self.update(sessionUpdate=kind, content={"type": "text", "text": text})

    def start_tool(self, event: dict[str, Any]) -> None:
        self.tool = uuid.uuid4().hex
        self.output = ""
        args = event.get("args") or {}
        name = event.get("name", "tool")
        self.update(sessionUpdate="tool_call", toolCallId=self.tool, title=str(args.get("description") or name),
                    kind="execute" if name == "bash" else "other", status="in_progress", rawInput=args)

    def tool_update(self, text: str, status: str) -> None:
        if self.tool:
            self.update(sessionUpdate="tool_call_update", toolCallId=self.tool, status=status,
                        content=[{"type": "content", "content": {"type": "text", "text": text}}])

    def event(self, event: dict[str, Any]) -> None:
        with self.lock:
            if not self.active:
                return
            kind = event["type"]
            if kind in ("text", "reasoning"):
                self.text("agent_message_chunk" if kind == "text" else "agent_thought_chunk", event.get("delta", ""))
            elif kind in ("retry", "transport_fallback"):
                # ACP chunks cannot be retracted; separate a restarted response from its partial predecessor.
                self.text("agent_message_chunk", "\n\n[Retrying the model request; partial output may repeat.]\n\n")
            elif kind == "tool_start":
                self.start_tool(event)
            elif kind == "tool_output" and self.tool:
                self.output = (self.output + event.get("delta", ""))[:control.OUTPUT_MAX]
                self.tool_update(self.output, "in_progress")
            elif kind == "tool_end":
                self.tool_update(event.get("output", ""), "completed" if event.get("ok") else "failed")
                self.tool = None
            elif kind == "turn_end":
                self.status = event["status"]
                # only a session another process took first ends in an error with the message handed back
                self.not_sent = self.status == "error" and bool(event.get("not_sent"))
                if self.status not in ("replied", "interrupted", "error"):
                    self.text("agent_message_chunk", event.get("summary", ""))

    def set_model(self, model: str) -> dict[str, Any]:
        with self.ctl.lock, self.lock:
            if model not in self.models:
                raise RpcError(-32602, "Choose an advertised model.")
            if self.active:
                self.next_model = model
            else:
                self.apply_model(model)
            return model_options(self.models, model)

    def apply_model(self, model: str) -> None:
        agent = self.ctl.agent
        try:
            with agent._session_lock():
                saved = json.loads(osutil.read_text(self.ctl.dir / "config.json"))
                if model_route(saved) != model_route(agent.cfg):
                    raise RpcError(-32000, "The session model or connection changed in another Freehand instance. "
                                           "Reload the session before selecting a model.")
                if model != agent.cfg["model"]:
                    agent.sync()
                    self.ctl.apply_configuration("model", model, save_default=False)
        except SessionBusy:
            raise RpcError(-32000, "Session is running in another Freehand process.") from None

    def prompt(self, rid: Any, blocks: Any, finish: Callable[[Any, dict], None]) -> None:
        text, images = content(blocks)
        with self.lock:
            if self.active:
                raise RpcError(-32000, "A prompt is already running in this session.")
            if session.credentials_problem(self.ctl.agent.cfg):
                raise RpcError(-32000, "Authentication required. Run `freehand login` in a terminal first.")
            self.active, self.cancelled, self.status, self.not_sent = True, False, "error", False
        try:
            self.ctl.send(text, images)
        except Exception:
            self.active = False
            raise

        def wait() -> None:
            self.ctl.worker.join()
            while True:
                self.cancel_done.wait()
                with self.ctl.lock, self.lock:
                    if not self.cancel_done.is_set():
                        continue
                    if self.tool:
                        self.tool_update(self.output, "failed")
                        self.tool = None
                    model, self.next_model = self.next_model, None
                    if model is not None:
                        try:
                            self.apply_model(model)
                        except Exception:
                            # The selection was acknowledged already. Correct it if it could not be applied.
                            self.update(sessionUpdate="config_option_update",
                                        **model_options(self.models, self.ctl.agent.cfg["model"]))
                    reasons = {"replied": "end_turn", "done": "end_turn", "stopped_refusal": "refusal",
                               "stopped_max_turns": "max_turn_requests", "context_full": "max_tokens"}
                    if self.not_sent:
                        # -32000 as for the busy check in prompt(): nothing was recorded, so the client may resend
                        reply = {"error": {"code": -32000, "message": "Session is running in another Freehand "
                                                                      "process; the prompt was not sent."}}
                    elif self.cancelled or self.status == "interrupted":
                        reply = {"result": {"stopReason": "cancelled"}}
                    elif self.status in reasons:
                        reply = {"result": {"stopReason": reasons[self.status]}}
                    else:
                        reply = {"error": {"code": -32603,
                                           "message": "The Freehand turn failed or reached a usage limit."}}
                    self.active = False
                    finish(rid, reply)
                    return

        self.finished = threading.Thread(target=wait, name="freehand-acp-prompt", daemon=True)
        self.finished.start()

    def cancel(self) -> None:
        with self.lock:
            if not self.active:
                return
            self.cancelled = True
            self.cancel_done.clear()
        try:
            self.ctl.interrupt()
            self.broker.cancel()
        finally:
            self.cancel_done.set()

    def replay(self) -> None:
        for event in control.history(self.ctl.dir):
            kind = event["type"]
            if kind in ("user", "assistant", "thought"):
                self.text({"user": "user_message_chunk", "assistant": "agent_message_chunk",
                           "thought": "agent_thought_chunk"}[kind], event.get("text", ""))
                for name in event.get("pictures", []):
                    data, mime = self.ctl.image_file(str(self.ctl.dir / "images" / name))
                    self.update(sessionUpdate="user_message_chunk", content={"type": "image", "mimeType": mime,
                                                                            "data": base64.b64encode(data).decode()})
            elif kind == "tool":
                self.start_tool(event)
                self.tool_update(event.get("output", ""), "completed" if event.get("ok") else "failed")
                self.tool = None

    def close(self) -> None:
        self.cancel()
        self.ctl.closed = True
        self.ctl.suggestions.cancel()
        if self.ctl.tail:
            self.ctl.tail.set()
        if self.finished:
            self.finished.join(10)
        self.broker.close()
        self.ctl.listeners.remove(self.event)


class Server:
    def __init__(self, write: Callable[[dict], None], overrides: dict[str, Any] | None = None):
        self.write, self.overrides = write, overrides or {}
        self.initialized = False
        self.sessions: dict[str, Conversation] = {}
        self.pending: set[Any] = set()
        self.lock = threading.Lock()
        self.sessions_lock = threading.Lock()
        self.closed = threading.Event()
        self.setup_requests: queue.Queue[tuple[str, Any, Any]] = queue.Queue(maxsize=8)
        threading.Thread(target=self.run_setups, name="freehand-acp-setup", daemon=True).start()

    def finish(self, rid: Any, reply: dict[str, Any]) -> None:
        with self.lock:
            if not self.closed.is_set():
                self.write({"jsonrpc": "2.0", "id": rid, **reply})
            self.pending.discard(rid)

    def run_setups(self) -> None:
        while not self.closed.is_set():
            try:
                method, params, rid = self.setup_requests.get(timeout=.1)
            except queue.Empty:
                continue
            if not self.closed.is_set():
                self.respond(method, params, rid, notification=False)

    def receive(self, raw: bytes) -> None:
        try:
            msg = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self.write({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
            return
        if (not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str)
                or ("id" in msg and type(msg["id"]) not in (int, str, type(None)))):
            self.write({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}})
            return
        method, rid = msg["method"], msg.get("id")
        notification = "id" not in msg
        if notification and method != "session/cancel":
            return
        if not notification:
            with self.lock:
                if rid in self.pending:
                    # Do not send a second response bearing the id of the still-running request.
                    self.write({"jsonrpc": "2.0", "id": None,
                                "error": {"code": -32600, "message": "Duplicate outstanding request id"}})
                    return
                self.pending.add(rid)
        params = msg.get("params", {})
        if self.initialized and method in SETUP_METHODS:
            # Catalog discovery may wait on a provider. Keep accepting cancellations while setup runs in order.
            try:
                self.setup_requests.put_nowait((method, params, rid))
            except queue.Full:
                self.finish(rid, {"error": {"code": -32000, "message": "Too many pending session setup requests."}})
            return
        self.respond(method, params, rid, notification=notification)

    def respond(self, method: str, params: Any, rid: Any, *, notification: bool) -> None:
        try:
            if not isinstance(params, dict):
                raise RpcError(-32602, "params must be an object.")
            result = self.dispatch(method, params, rid)
            if method == "session/prompt":
                return
            reply = {"result": result}
        except RpcError as exc:
            reply = {"error": {"code": exc.code, "message": exc.message}}
        except ValueError:
            reply = {"error": {"code": -32602, "message": "Invalid session or MCP configuration."}}
        except control.ControlError:
            reply = {"error": {"code": -32000, "message": "Session is busy or unavailable."}}
        except Exception:
            # Client MCP values and provider errors may carry secrets. Protocol diagnostics must not echo them.
            reply = {"error": {"code": -32603, "message": "Freehand could not complete the request."}}
        if not notification:
            self.finish(rid, reply)

    def dispatch(self, method: str, params: dict[str, Any], rid: Any) -> dict[str, Any]:
        if method == "initialize":
            if self.initialized:
                raise RpcError(-32600, "Already initialized.")
            if type(params.get("protocolVersion")) is not int or params["protocolVersion"] < 1:
                raise RpcError(-32602, "protocolVersion must be a positive integer.")
            if not isinstance(params.get("clientCapabilities", {}), dict):
                raise RpcError(-32602, "clientCapabilities must be an object.")
            self.initialized = True
            return {"protocolVersion": 1, "agentInfo": {"name": "freehand", "version": __version__},
                    "agentCapabilities": {"loadSession": True,
                                          "sessionCapabilities": {"options": {}},
                                          "promptCapabilities": {"image": True, "embeddedContext": True},
                                          "mcpCapabilities": {"http": True, "sse": False}}, "authMethods": []}
        if not self.initialized:
            raise RpcError(-32600, "Initialize the connection first.")
        if method == "session/options":
            cwd = self.cwd(params)
            cfg = (self.saved_session(params, cwd, missing_code=-32002)[1] if params.get("sessionId") is not None
                   else session.new_config(cwd, interactive=True, overrides=self.overrides))
            models = model_choices(cfg)
            return model_options(models, starting_model(cfg, models))
        if method in ("session/new", "session/load"):
            return self.open(params, load=method == "session/load")
        if method not in ("session/prompt", "session/cancel", "session/set_config_option"):
            raise RpcError(-32601, "Method not found")
        sid = string(params, "sessionId")
        with self.sessions_lock:
            conv = self.sessions.get(sid)
            if conv is None:
                code = -32002 if method == "session/set_config_option" else -32602
                raise RpcError(code, "Unknown sessionId; create or load the session first.")
            if method == "session/set_config_option":
                kind = params.get("type", "id")
                if string(params, "configId") != "model" or not isinstance(kind, str) or kind == "boolean":
                    raise RpcError(-32602, "Only the model select option can be set.")
                return conv.set_model(string(params, "value"))
            if method == "session/cancel":
                conv.cancel()
            else:
                conv.prompt(rid, params.get("prompt"), self.finish)
        return {}

    @staticmethod
    def cwd(params: dict[str, Any]) -> Path:
        cwd = Path(string(params, "cwd"))
        if not cwd.is_absolute() or not cwd.is_dir():
            raise RpcError(-32602, "cwd must be an existing absolute directory.")
        return cwd.resolve()

    @staticmethod
    def saved_session(params: dict[str, Any], cwd: Path, *, missing_code: int) -> tuple[Path, dict[str, Any]]:
        sid = string(params, "sessionId")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", sid):
            raise RpcError(-32602, "Invalid sessionId.")
        directory = session.sessions_dir() / sid
        if directory.is_symlink() or not (directory / "config.json").is_file():
            raise RpcError(missing_code, "Session not found.")
        config = json.loads(osutil.read_text(directory / "config.json"))
        if Path(config["workdir"]).resolve() != cwd:
            raise RpcError(-32602, "cwd does not match the saved session directory.")
        return directory, config

    def open(self, params: dict[str, Any], *, load: bool) -> dict[str, Any]:
        cwd = self.cwd(params)
        model = initial_model(params)
        specs = acp_mcp.validate(params.get("mcpServers"), cwd)
        with self.sessions_lock:
            if self.closed.is_set():
                return {}
            old = self.sessions.get(string(params, "sessionId")) if load else None
            if old and old.active:
                raise RpcError(-32000, "Cannot load a session while a prompt is running.")
            if len(self.sessions) >= 64 and old is None:
                raise RpcError(-32001, "Too many open sessions; start another ACP connection.")
            if load:
                directory, cfg = self.saved_session(params, cwd, missing_code=-32602)
            else:
                directory = session.create(cwd, interactive=True, overrides=self.overrides)
                cfg = json.loads(osutil.read_text(directory / "config.json"))
        models = model_choices(cfg)
        with self.sessions_lock:
            if self.closed.is_set():
                return {}
            if old and old.active:
                raise RpcError(-32000, "Cannot load a session while a prompt is running.")
            saved = json.loads(osutil.read_text(directory / "config.json"))
            if model_route(saved) != model_route(cfg):
                raise RpcError(-32000, "The session model or connection changed during discovery. Try loading again.")
            if old:
                old.close()
                del self.sessions[directory.name]
            return self.open_conversation(directory, cwd, specs, models, model, load=load)

    def open_conversation(self, directory: Path, cwd: Path, specs: dict[str, Any], models: list[str],
                          model: str | None, *, load: bool) -> dict[str, Any]:
        broker = acp_mcp.Broker(directory, specs)
        try:
            ctl = control.Controller(directory, cwd)
            if ctl.locked_elsewhere():
                ctl.closed = True
                raise RpcError(-32000, "Session is running in another Freehand process.")
            known = acp_mcp.servers(session.load_settings(), directory)
            names = [name for name, spec in known.items() if not spec.get("_acp_removed")]
            ctl.mcp_names = names
            if load and not ctl.fresh:
                ctl.mcp_refresh = ("<context>\nMCP connections have been refreshed for this session. "
                                   "The current server list replaces the earlier list.\n"
                                   + (mcp.note(names, session.own_command() + " mcp") if names else "No MCP servers.")
                                   + "\n</context>")
            conv = Conversation(ctl, broker, self.write)
            conv.models = models
            selected = starting_model(ctl.agent.cfg, models, model)
            if selected and selected != ctl.agent.cfg["model"]:
                with contextlib.suppress(control.ControlError, RpcError):
                    conv.set_model(selected)
            if load:
                conv.replay()
            self.sessions[directory.name] = conv
        except Exception:
            if "ctl" in locals():
                ctl.closed = True
                ctl.suggestions.cancel()
            broker.close()
            raise
        result = model_options(conv.models, ctl.agent.cfg["model"])
        if not load:
            result["sessionId"] = directory.name
        return result

    def close(self) -> None:
        self.closed.set()
        with self.sessions_lock:
            sessions = list(self.sessions.values())
            self.sessions.clear()
        for conv in sessions:
            conv.cancel()
        for conv in sessions:
            conv.close()


class Stdio:
    """Bounded output: memory stays bounded however slowly the client reads, and a client that stops reading holds up a
    sender (and with it a cancellation) for at most STALL_S, after which it counts as gone."""
    STALL_S = 5                      # how long the client may leave one message unread before it counts as gone

    def __init__(self):
        self.queue: queue.Queue[bytes] = queue.Queue(maxsize=128)
        self.stopped = threading.Event()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.write, name="freehand-acp-stdout", daemon=True)
        self.thread.start()

    def send(self, msg: dict[str, Any]) -> None:
        if self.stopped.is_set():
            return
        data = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")
        # A burst, such as the replay of a long session on session/load, outruns the writer even while the client
        # reads: wait for room. write() decides when the client has stopped reading, and sets stopped then.
        while not self.stopped.is_set():
            with contextlib.suppress(queue.Full):
                self.queue.put(data, timeout=.1)
                return

    def write(self) -> None:
        fd = sys.stdout.fileno()
        os.set_blocking(fd, False)
        try:
            while not self.stopped.is_set():
                try:
                    data = memoryview(self.queue.get(timeout=.1))
                except queue.Empty:
                    if self.done.is_set():
                        return
                    continue
                deadline = time.monotonic() + self.STALL_S
                while data and not self.stopped.is_set():
                    if time.monotonic() > deadline:
                        self.stopped.set()
                        break
                    if select.select([], [fd], [], .1)[1]:
                        try:
                            data = data[os.write(fd, data):]
                        except BlockingIOError:
                            continue
        except OSError:
            pass
        finally:
            self.stopped.set()                 # however the writer ends, no sender is left waiting for room


def run(overrides: dict[str, Any] | None = None) -> int:
    wire = Stdio()
    server = Server(wire.send, overrides)
    buffer = b""
    previous = signal.getsignal(signal.SIGTERM)

    def stop(*_: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        fd = sys.stdin.fileno()
        while not wire.stopped.is_set():
            if not select.select([fd], [], [], .1)[0]:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            buffer += chunk
            while b"\n" in buffer:
                raw, buffer = buffer.split(b"\n", 1)
                if len(raw) > MAX_BYTES:
                    raise RpcError(-32600, "ACP message exceeds 16 MiB.")
                server.receive(raw)
            if len(buffer) > MAX_BYTES:
                raise RpcError(-32600, "ACP message exceeds 16 MiB.")
    except RpcError as exc:
        wire.send({"jsonrpc": "2.0", "id": None, "error": {"code": exc.code, "message": exc.message}})
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        with contextlib.suppress(KeyboardInterrupt):
            server.close()
        wire.done.set()
        wire.thread.join(6)
        signal.signal(signal.SIGTERM, previous)
    return 0
