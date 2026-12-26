"""Offline catalog generation, lookup precedence and connection metadata; no inference calls."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from freehand import modelmetadata, session, stats, ui
from freehand.runtime import auth
import test_workbench as wb
from test_connections import add

client = wb.client


def catalog_entry(context=96000, output=12000, **extra):
    return {"limit": {"context": context, "output": output}, "modalities": {"input": ["text", "image"]},
            "reasoning": True, **extra}


def test_catalog_conflicts_are_conservative_deterministic_and_exact_ids_win():
    catalog = {"a": {"models": {"same": catalog_entry(96000, 12000),
                                 "maker/same": catalog_entry(64000, 8000),
                                 "maker/other": catalog_entry(72000, 9000)}},
               "b": {"models": {"same": catalog_entry(48000, 16000, reasoning=False,
                                                       modalities={"input": ["text"]})}}}
    result = modelmetadata.build(catalog)
    assert result == modelmetadata.build(dict(reversed(list(catalog.items()))))
    assert result["same"] == {"context_window": 48000, "max_output_tokens": 12000,
                              "input_modalities": ["text"], "reasoning": False}
    assert result["maker/same"]["context_window"] == 64000
    assert result["other"] == result["maker/other"]


@pytest.mark.parametrize("bad", [None, "unknown", True, 0, -1, 1.5, 100_000_001, float("nan")])
def test_invalid_limits_are_not_suggested(bad):
    assert modelmetadata.build({"p": {"models": {"m": {"limit": {"context": bad, "output": bad}}}}}) == {}
    assert modelmetadata.clean({"context_window": bad, "max_output_tokens": bad}) == {}


def test_malformed_catalog_fields_and_private_fields_do_not_escape():
    catalog = {"broken": None, "no-models": {"models": []}, "p": {"models": {
        "invalid": "bad", "empty": {"limit": [], "modalities": [], "reasoning": "true"},
        "good": catalog_entry(api_key="not-metadata", pricing={"input": 42}),
    }}}
    assert set(modelmetadata.build(catalog)) == {"good"}
    assert set(modelmetadata.build(catalog)["good"]) == {
        "context_window", "max_output_tokens", "input_modalities", "reasoning"}


def test_generator_is_reproducible_offline_and_does_not_replace_snapshot_with_empty_catalog(tmp_path):
    source, output = tmp_path / "catalog.json", tmp_path / "metadata.json"
    source.write_text(json.dumps({"p": {"models": {"coder": catalog_entry()}}}))
    script = Path(__file__).resolve().parents[1] / "scripts/model-metadata.py"
    command = [sys.executable, str(script), "--source", str(source), "--output", str(output)]
    subprocess.run(command, check=True, capture_output=True)
    first = output.read_bytes()
    subprocess.run(command, check=True, capture_output=True)
    assert output.read_bytes() == first
    generated = json.loads(first)
    assert generated["source"] == session.DEFAULT_CATALOG_URL and len(generated["sha256"]) == 64
    assert generated["models"]["coder"]["max_output_tokens"] == 12000
    source.write_text("{}")
    assert subprocess.run(command, capture_output=True).returncode != 0
    assert output.read_bytes() == first


def test_bundle_is_shipped_as_package_data_and_contains_only_valid_metadata():
    root = Path(__file__).resolve().parents[1]
    models = modelmetadata.bundled()
    assert len(models) > 3900
    assert all(value == modelmetadata.clean(value) for value in models.values())
    assert '"model-metadata.json"' in (root / "pyproject.toml").read_text()
    assert "model-metadata.json" in (root / "THIRD_PARTY_NOTICES.md").read_text()
    assert modelmetadata.lookup("not-a-real-model-123") == {}
    assert all(len(line) <= 120 for line in (root / "src/freehand/model-metadata.json").read_text().splitlines())


def test_cache_and_existing_tables_precede_bundle_and_sessions_respect_overrides(tmp_path, monkeypatch):
    monkeypatch.setattr(modelmetadata, "bundled", lambda: {
        "catalog-coder": {"context_window": 96000, "max_output_tokens": 12000, "reasoning": True},
        "gpt-6-astra": {"context_window": 999999},
    })
    assert session.context_window("catalog-coder") == 96000
    assert session.context_window("vendor/catalog-coder") == 96000
    assert session.context_window("gpt-6-astra") == 272000
    assert session.model_metadata("catalog-coder")["max_output_tokens"] == 12000
    session._atomic_write_json(auth.home() / "models.json", {"models": {
        "catalog-coder": {"context_window": 42000, "max_output_tokens": 4000, "reasoning": False, "secret": "omit"}}})
    assert session.model_metadata("catalog-coder") == {
        "context_window": 42000, "max_output_tokens": 4000, "reasoning": False}
    cfg = session.new_config(tmp_path, interactive=True, overrides={"model": "catalog-coder"})
    assert cfg["context_window"] == 42000
    cfg = session.new_config(tmp_path, interactive=True,
                             overrides={"model": "catalog-coder", "context_window": 20000})
    assert cfg["context_window"] == 20000
    session.model_metadata("catalog-coder")["reasoning"] = "changed"
    assert modelmetadata.lookup("catalog-coder")["reasoning"] is True


def test_sync_uses_same_capabilities_and_keeps_price_support(monkeypatch):
    monkeypatch.setattr(auth, "get_json", lambda *a, **kw: {"p": {"models": {
        "metadata-test": catalog_entry(cost={"input": 2.0, "output": 8.0})}}})
    assert session.sync_catalog() == 1
    assert session.model_metadata("metadata-test") == {
        "context_window": 96000, "max_output_tokens": 12000,
        "input_modalities": ["image", "text"], "reasoning": True}
    assert session.models_cache()["models"]["metadata-test"]["pricing"]["input"] == 2e-6


def test_metadata_endpoint_is_local_read_only_and_discovery_keeps_its_id_list(client, monkeypatch):
    monkeypatch.setattr(modelmetadata, "bundled", lambda: {"coder": {"context_window": 96000}})
    monkeypatch.setattr(auth, "get_json", lambda *a, **kw: pytest.fail("must not fetch a catalog or call a model"))
    before = session.read_settings()
    assert wb.get(client, "model-metadata", model="coder")[1] == {
        "model": "coder", "metadata": {"context_window": 96000}}
    assert wb.get(client, "model-metadata", model="unknown")[1]["metadata"] == {}
    assert wb.get(client, "model-metadata", model="x" * 501)[0] == 400
    assert session.read_settings() == before
    cid = add(client)
    monkeypatch.setattr(ui, "list_models", lambda cfg: ["coder", "unknown"])
    result = wb.post(client, "connection-models", id=cid)[1]
    assert result["models"] == ["coder", "unknown"]
    assert result["metadata"] == {"coder": {"context_window": 96000}, "unknown": {}}


def test_bundle_lookup_returns_independent_values_and_missing_snapshot_is_optional(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(modelmetadata, "bundled", lambda: {"m": {"input_modalities": ["text"]}})
        modelmetadata.lookup("m")["input_modalities"].append("image")
        assert modelmetadata.lookup("m")["input_modalities"] == ["text"]
    with monkeypatch.context() as patch:
        def missing(*args, **kwargs):
            raise FileNotFoundError("snapshot unavailable")
        patch.setattr(Path, "read_text", missing)
        assert modelmetadata.bundled.__wrapped__() == {}


@pytest.mark.parametrize("model", ["glm-5.4", "glm-5.3", "glm-5.3-flash"])
def test_glm_limits_and_prices_are_z_ais_own(model):
    metadata = session.model_metadata(model, cache={model: {"max_output_tokens": 8192}},     # the catalog's smallest
                                      api_base="https://api.z.ai/api/coding/paas/v4")
    assert metadata["context_window"] == 1048576 and metadata["max_output_tokens"] == 131072
    assert stats.estimate(model, 1_000_000, 0, 0, 0) > stats.estimate(model, 1_000_000, 1_000_000, 0, 0) > 0


@pytest.mark.parametrize("api_base", [None, "https://gateway.example/v1", "https://quiz.ai/v1"])
def test_z_ais_output_limit_is_not_assumed_of_other_services(api_base):
    model = "glm-5.3-flash"
    known = session.model_metadata(model, cache={model: {"max_output_tokens": 8192}}, api_base=api_base)
    assert known["max_output_tokens"] == 8192
    listed = modelmetadata.lookup("z-ai/glm-5.3-flash")["max_output_tokens"]
    assert session.model_metadata("z-ai/glm-5.3-flash", cache={}, api_base=api_base)["max_output_tokens"] == listed


def test_the_glm_coding_plan_has_its_own_address():
    assert session.service_of("openai-chat", "https://api.z.ai/api/coding/paas/v4") == "zai-coding"
    assert session.service_of("openai-chat", "https://api.z.ai/api/paas/v4") == "zai"
