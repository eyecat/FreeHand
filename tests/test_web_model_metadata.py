"""Model limit suggestions use local metadata, preserve edits and stay scoped to the chosen model."""
from __future__ import annotations

import json

import pytest

from browser_ui import review_screenshots
from freehand import modelmetadata, session, ui
import test_web_e2e as e2e
import test_web_model_settings as settings
import test_workbench as wb
from test_web_workbench import start

client = wb.client
chrome_page = e2e.chrome_page


@pytest.fixture
def catalog(monkeypatch):
    models = {"catalog-one": {"context_window": 96000, "max_output_tokens": 12000},
              "catalog-two": {"context_window": 48000, "max_output_tokens": 6000}}
    monkeypatch.setattr(modelmetadata, "bundled", lambda: models)
    monkeypatch.setattr(ui, "list_models", lambda cfg: [*models, "private-model"])
    monkeypatch.setattr(ui, "models_now", ui.list_models)
    session.write_settings({**session.read_settings(), "provider": "openai-chat",
                            "api_base": "https://custom.example/v1", "auth": "none", "model": "private-model"})
    return models


def value(page, label):
    return page.eval(f"document.querySelector('[aria-label={json.dumps(label)}]').value")


def limits(page, context, output):
    page.wait_for(f"document.querySelector('[aria-label=\"Context window\"]').value === '{context}' && "
                  f"document.querySelector('[aria-label=\"Output token limit\"]').value === '{output}'")


def choose(page, model):
    page.eval("(() => {const s = document.querySelector('[aria-label=\"Available models\"]'); "
              f"s.value={json.dumps(model)}; s.dispatchEvent(new Event('change', {{bubbles:true}}));}})()")


def test_selecting_and_typing_fill_limits_and_unknown_models_clear_only_automatic_values(client, chrome_page, catalog):
    sid = wb.create(client)
    start(chrome_page, client, sid)
    settings.open_models(chrome_page)
    settings.click(chrome_page, "Load models")
    chrome_page.wait_for("document.querySelector('[aria-label=\"Available models\"]')?.options.length === 4")
    chrome_page.eval("window.metadataLookups = 0; window.originalApi = api; api = (path, body) => { "
                     "if (path.includes('/model-metadata?')) metadataLookups++; return originalApi(path, body); }")
    choose(chrome_page, "catalog-one")
    limits(chrome_page, 96000, 12000)
    assert chrome_page.eval("metadataLookups") == 0
    choose(chrome_page, "catalog-two")
    limits(chrome_page, 48000, 6000)
    settings.edit(chrome_page, "Context window", "32000")
    settings.edit(chrome_page, "Default model", "private-model")
    limits(chrome_page, 32000, "")
    chrome_page.wait_for("document.querySelector('.model-limit-note').textContent.includes('No limits')")
    settings.edit(chrome_page, "Default model", "catalog-one")
    limits(chrome_page, 32000, 12000)
    settings.edit(chrome_page, "Output token limit", "")
    settings.edit(chrome_page, "Default model", "catalog-two")
    limits(chrome_page, 32000, "")
    assert session.read_settings()["model"] == "private-model"
    assert client.hub.controller(sid).agent.meta["model_calls"] == 0
    assert not chrome_page.exceptions


def test_the_suggested_output_limit_follows_the_address(client, chrome_page, catalog):
    catalog["glm-5.3-flash"] = {"context_window": 200000, "max_output_tokens": 32768}
    start(chrome_page, client, wb.create(client))
    settings.open_models(chrome_page)
    settings.edit(chrome_page, "Default model", "glm-5.3-flash")
    limits(chrome_page, 1048576, 32768)
    settings.edit(chrome_page, "Endpoint", "https://api.z.ai/api/coding/paas/v4")         # Z.ai's own limit
    limits(chrome_page, 1048576, 131072)
    settings.edit(chrome_page, "Endpoint", "https://gateway.example/v1")
    limits(chrome_page, 1048576, 32768)


def test_automatic_limits_save_per_model_and_existing_sessions_stay_unchanged(client, chrome_page, catalog):
    sid = wb.create(client)
    controller = client.hub.controller(sid)
    before = dict(controller.agent.cfg)
    start(chrome_page, client, sid)
    settings.open_models(chrome_page)
    settings.edit(chrome_page, "Default model", "catalog-one")
    # Save immediately, before the debounced lookup has finished.
    settings.save(chrome_page)
    settings.loaded(chrome_page)
    saved = session.read_settings()
    assert not saved.get("context_window") and not saved.get("max_output_tokens")
    assert saved["model_options"] == {"catalog-one": catalog["catalog-one"]}
    cfg = session.new_config(client.hub.cwd, interactive=True)
    assert cfg["context_window"] == 96000 and cfg["max_output_tokens"] == 12000
    assert session.model_changes(cfg, "catalog-two")["context_window"] == 48000
    assert session.model_changes(cfg, "catalog-two")["max_output_tokens"] is None
    assert controller.agent.cfg == before
    settings.edit(chrome_page, "Default model", "catalog-two")
    limits(chrome_page, 48000, 6000)
    settings.save(chrome_page)
    settings.loaded(chrome_page)
    assert session.read_settings()["model_options"] == catalog
    assert controller.agent.meta["model_calls"] == 0


def test_editing_and_clearing_saved_suggestions_updates_the_same_model(client, chrome_page, catalog):
    session.save_setting("model", "catalog-one")
    session.save_setting("model_options", {"catalog-one": catalog["catalog-one"]})
    start(chrome_page, client, wb.create(client))
    settings.open_models(chrome_page)
    limits(chrome_page, 96000, 12000)
    settings.edit(chrome_page, "Context window", "32000")
    settings.edit(chrome_page, "Output token limit", "4000")
    settings.save(chrome_page)
    settings.loaded(chrome_page)
    cfg = session.new_config(client.hub.cwd, interactive=True)
    assert cfg["context_window"] == 32000 and cfg["max_output_tokens"] == 4000
    assert session.read_settings()["model_options"] == {
        "catalog-one": {"context_window": 32000, "max_output_tokens": 4000}}
    assert not session.read_settings().get("context_window")
    limits(chrome_page, 32000, 4000)
    settings.edit(chrome_page, "Output token limit", "")
    settings.save(chrome_page)
    settings.loaded(chrome_page)
    assert session.read_settings()["model_options"] == {"catalog-one": {"context_window": 32000}}
    assert session.new_config(client.hub.cwd, interactive=True)["max_output_tokens"] is None
    limits(chrome_page, 32000, "")
    settings.edit(chrome_page, "Override context_window", "")
    settings.save(chrome_page)
    settings.loaded(chrome_page)
    assert session.read_settings()["model_options"] == {"catalog-one": {}}
    limits(chrome_page, "", "")
    chrome_page.wait_for("document.querySelector('.model-limit-note').textContent.includes('inherits')")


def test_unsaved_custom_connection_can_fill_limits_without_loading_remote_models(client, chrome_page, catalog):
    start(chrome_page, client, wb.create(client))
    before = session.read_settings()
    settings.open_models(chrome_page)
    settings.click(chrome_page, "Add connection")
    chrome_page.wait_for("Boolean(document.querySelector('[aria-label=\"Service preset\"]'))")
    settings.choose(chrome_page, "Service preset", "custom")
    chrome_page.wait_for("Boolean(document.querySelector('[aria-label=\"Default model\"]'))")
    settings.edit(chrome_page, "Default model", "catalog-one")
    limits(chrome_page, 96000, 12000)
    assert session.read_settings() == before
    settings.edit(chrome_page, "Connection name", "Offline suggestions")
    settings.edit(chrome_page, "Endpoint", "https://example.test/v1")
    settings.choose(chrome_page, "Authentication", "none")
    settings.click(chrome_page, "Save")
    chrome_page.wait_for("[...document.querySelectorAll('.toast')].some(n => n.textContent.includes('saved'))")
    profile = next(p for p in session.read_settings()["connections"].values() if p["name"] == "Offline suggestions")
    assert profile["config"]["model_options"] == {"catalog-one": catalog["catalog-one"]}
    assert not profile["config"].get("context_window")


def test_existing_manual_connection_limits_are_not_replaced(client, chrome_page, catalog):
    session.save_setting("context_window", 20000)
    session.save_setting("max_output_tokens", 1000)
    start(chrome_page, client, wb.create(client))
    settings.open_models(chrome_page)
    settings.edit(chrome_page, "Default model", "catalog-one")
    limits(chrome_page, 20000, 1000)
    settings.save(chrome_page)
    settings.loaded(chrome_page)
    cfg = session.new_config(client.hub.cwd, interactive=True)
    assert cfg["context_window"] == 20000 and cfg["max_output_tokens"] == 1000
    assert not session.read_settings().get("model_options")


def test_removing_known_model_override_does_not_restore_it_from_catalog(client, chrome_page, catalog):
    session.save_setting("model", "catalog-one")
    session.save_setting("model_options", {"catalog-one": {"context_window": 32000, "max_output_tokens": 4000}})
    start(chrome_page, client, wb.create(client))
    settings.open_models(chrome_page)
    limits(chrome_page, 32000, 4000)
    settings.click(chrome_page, "Remove model override")
    limits(chrome_page, "", "")
    settings.save(chrome_page)
    settings.loaded(chrome_page)
    assert not session.read_settings().get("model_options")


def test_late_metadata_cannot_overwrite_a_newer_model_or_manual_edit(client, chrome_page, catalog):
    start(chrome_page, client, wb.create(client))
    settings.open_models(chrome_page)
    chrome_page.eval("window.originalApi = api; api = (path, body) => "
                     "path.includes('/model-metadata?') && path.includes('catalog-one') ? "
                     "new Promise(resolve => { window.finishMetadata = () => resolve({metadata: "
                     "{context_window:96000, max_output_tokens:12000}}); }) : originalApi(path, body)")
    settings.edit(chrome_page, "Default model", "catalog-one")
    chrome_page.wait_for("typeof window.finishMetadata === 'function'")
    settings.edit(chrome_page, "Context window", "7777")
    settings.edit(chrome_page, "Default model", "catalog-two")
    limits(chrome_page, 7777, 6000)
    chrome_page.eval("finishMetadata()")
    limits(chrome_page, 7777, 6000)
    assert not chrome_page.exceptions


def test_lookup_failure_keeps_custom_model_usable(client, chrome_page, catalog):
    start(chrome_page, client, wb.create(client))
    settings.open_models(chrome_page)
    chrome_page.eval("window.originalApi = api; api = (path, body) => path.includes('/model-metadata?') "
                     "? Promise.reject(new Error('offline fixture')) : originalApi(path, body)")
    settings.edit(chrome_page, "Default model", "another-private-model")
    chrome_page.wait_for("document.querySelector('.model-limit-note').textContent.includes('Could not read')")
    settings.edit(chrome_page, "Output token limit", "2000")
    settings.save(chrome_page)
    settings.loaded(chrome_page)
    assert session.read_settings()["model"] == "another-private-model"
    assert session.read_settings()["max_output_tokens"] == 2000


def test_real_bundled_metadata_in_chinese_desktop_and_mobile(client, chrome_page, monkeypatch):
    chrome_page.call("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-reduced-motion", "value": "reduce"}]})
    # Only model discovery is scripted; the limits shown in the screenshot are from the shipped snapshot.
    monkeypatch.setattr(ui, "list_models", lambda cfg: ["Qwen/Qwen3-32B"])
    monkeypatch.setattr(ui, "models_now", ui.list_models)
    status, _ = wb.post(client, "connection", name="自定义模型连接", default=True, config={
        "provider": "openai-chat", "api_base": "https://gateway.example/v1", "auth": "none", "model": "Qwen/Qwen3-32B"})
    assert status == 200
    start(chrome_page, client, wb.create(client))
    chrome_page.eval("keep('freehand.appearance', {...recall('freehand.appearance',{}),language:'zh'})")
    chrome_page.eval("window.freehandStorage.flush()")
    chrome_page.call("Page.reload")
    # Reload can briefly expose a document without its root element on CI browsers.
    chrome_page.wait_for("document.documentElement?.lang === 'zh-CN' && Boolean(window.freehandWorkbench)")
    chrome_page.eval("void openSettings('account', 'advanced')")
    chrome_page.wait_for("Boolean(document.querySelector('[data-section=models] [aria-label=上下文窗口]'))")
    expected = session.model_metadata("Qwen/Qwen3-32B")
    chrome_page.wait_for("document.querySelector('.model-limit-note')?.textContent.includes('已自动填入')")
    assert value(chrome_page, "上下文窗口") == str(expected["context_window"])
    assert value(chrome_page, "输出 Token 上限") == str(expected["max_output_tokens"])
    # Capture settled controls without depending on theme transitions or background-tab animation scheduling.
    chrome_page.eval("(() => {const style = document.createElement('style'); "
                     "style.textContent='*,*::before,*::after {animation:none!important;transition:none!important}'; "
                     "document.head.append(style);})()")
    for width, height, size in [(1440, 1100, "desktop"), (390, 844, "mobile")]:
        chrome_page.set_viewport(width, height)
        chrome_page.eval("document.querySelector('[aria-label=默认模型]').closest('.card').scrollIntoView({block:'start'})")
        assert chrome_page.eval("document.querySelector('.settings-page').scrollWidth "
                                "<= document.querySelector('.settings-page').clientWidth")
        chrome_page.eval("document.getAnimations().filter(a => Number.isFinite(a.effect?.getComputedTiming().endTime))"
                         ".forEach(a => a.finish())")
        review_screenshots(chrome_page, f"model-metadata-{size}")
    assert not chrome_page.exceptions
