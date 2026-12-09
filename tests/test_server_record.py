"""Record-only server power behavior without audio or NVIDIA hardware."""

import asyncio
from contextlib import asynccontextmanager
import json
import threading
import time

import httpx
import pytest

from test_server import FakeEngine, make_app, run_test, wait_for
from voice_to_speech import engine, guard, server
from voice_to_speech.config import Config, SettingsStore


class TrackingEngine(FakeEngine):
    def __init__(self):
        super().__init__()
        self.cached = {}
        self.loaded = []
        self.unloaded = []

    def states(self):
        return self.cached.copy()

    def get(self, name):
        self.loaded.append(name)
        self.cached[name] = {"state": "ready", "device": "cpu", "error": None}
        return self.handle

    def unload(self, name):
        self.unloaded.append(name)
        del self.cached[name]


@asynccontextmanager
async def connected(app):
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost:8765") as client:
            yield client


SOURCES = {"system": False, "mic": False}
PROCESSING_OFF = "Обробку вимкнено. Увімкніть обробку або виберіть «Записати аудіо»."


@pytest.fixture
def low_power(monkeypatch):
    power = {
        "on_ac": False,
        "battery_percent": 10,
        "profile": "power-saver",
        "discharging": True,
        "low_power": True,
    }
    monkeypatch.setattr(server, "power_status", lambda: power.copy())
    return power


async def processing(client):
    response = await client.get("/api/status")
    assert response.status_code == 200
    return response.json()["processing"]


def test_low_power_startup_skips_preload_and_ignores_later_power_changes(tmp_path, monkeypatch, low_power):
    def forbidden(_manager):
        pytest.fail("Whisper device requested with processing off")

    monkeypatch.setattr(engine.ModelManager, "_device", forbidden)
    models = engine.ModelManager(tmp_path / "models")
    app = make_app(tmp_path, models)

    async def exercise():
        async with connected(app) as client:
            status = (await client.get("/api/status")).json()
            assert status["processing"] == {"enabled": False, "auto": True}
            assert status["models"] == {"cuda_hint": None}
            assert (await client.get("/api/guard/status")).json()["gpu_memory"] is None
            low_power.update(on_ac=True, profile="balanced", discharging=False, low_power=False)
            assert await processing(client) == {"enabled": False, "auto": True}
            response = await client.post("/api/settings", json={"live_model": "large-v3"})
            assert response.status_code == 200
            assert response.json()["live_model"] == "large-v3"
            assert models.states() == {}

    run_test(exercise())


@pytest.mark.parametrize("invalid", [{}, {"enabled": None}, {"enabled": 1}, {"enabled": "false"}, {"enabled": []}])
def test_processing_requires_a_boolean(tmp_path, invalid):
    app = make_app(tmp_path, TrackingEngine())

    async def exercise():
        async with connected(app) as client:
            response = await client.post("/api/processing", json=invalid)
            assert response.status_code == 422
            assert await processing(client) == {"enabled": True, "auto": True}

    run_test(exercise())


def test_runtime_toggle_does_not_persist_in_settings(tmp_path, low_power):
    app = make_app(tmp_path, TrackingEngine())
    settings_path = app.state.vts.config.settings_path

    async def exercise():
        async with connected(app) as client:
            assert (await client.post("/api/settings", json={"language": "uk"})).status_code == 200
            original = settings_path.read_bytes()
            rejected = await client.post("/api/settings", json={"live_transcription": True})
            assert rejected.status_code == 422
            response = await client.post("/api/processing", json={"enabled": True})
            assert response.status_code == 200
            assert response.json() == {"enabled": True, "auto": False}
            assert await processing(client) == {"enabled": True, "auto": False}
            assert "live_transcription" not in (await client.get("/api/settings")).json()
            assert settings_path.read_bytes() == original

        async with connected(make_app(tmp_path, TrackingEngine())) as client:
            assert await processing(client) == {"enabled": False, "auto": True}

    run_test(exercise())


def test_idle_disable_releases_whisper_and_queue_cache_then_enable_reloads(tmp_path, monkeypatch):
    trims = []
    monkeypatch.setattr(engine, "trim_memory", lambda: trims.append(True))
    models = TrackingEngine()
    app = make_app(tmp_path, models)
    queue = app.state.vts.jobs

    async def loaded_once():
        return models.loaded == ["large-v3-turbo"]

    async def reloaded():
        return models.loaded == ["large-v3-turbo", "large-v3"]

    async def exercise():
        async with connected(app) as client:
            await wait_for(loaded_once)
            with queue._condition:
                queue._file_handle = models.handle
                queue._file_requested = "large-v3-turbo"
                queue._last_file_use = time.monotonic()
            response = await client.post("/api/processing", json={"enabled": False})
            assert response.status_code == 200
            assert response.json() == {"enabled": False, "auto": False}
            assert models.unloaded == ["large-v3-turbo"]
            assert queue._file_handle is None
            assert queue._file_requested is None
            assert queue._last_file_use is None
            assert trims == [True]
            assert (await client.post("/api/settings", json={"live_model": "large-v3"})).status_code == 200
            response = await client.post("/api/processing", json={"enabled": True})
            assert response.status_code == 200
            assert response.json() == {"enabled": True, "auto": False}
            await wait_for(reloaded)

    run_test(exercise())


@pytest.mark.parametrize("owner", ["active", "finishing", "queued", "running", "summary"])
def test_cannot_disable_while_busy(tmp_path, monkeypatch, owner):
    models = TrackingEngine()
    app = make_app(tmp_path, models)
    state = app.state.vts

    def make_busy():
        if owner in ("active", "finishing"):
            snapshot = state.live.snapshot()
            snapshot.update({owner: True, "mode": "record"})
            monkeypatch.setattr(state.live, "snapshot", lambda: snapshot)
        elif owner in ("queued", "running"):
            monkeypatch.setattr(state.jobs, "counts", lambda: {owner: 1})
        else:
            monkeypatch.setattr(state.summary, "busy", lambda: True)

    async def loaded():
        return bool(models.cached)

    async def exercise():
        async with connected(app) as client:
            # A record session suppresses preload, so become busy only after the model is in memory.
            await wait_for(loaded)
            make_busy()
            response = await client.post("/api/processing", json={"enabled": False})
            assert response.status_code == 409
            assert await processing(client) == {"enabled": True, "auto": True}
            assert models.unloaded == []

    run_test(exercise())


def test_disable_during_preload_releases_after_load_completes(tmp_path, monkeypatch):
    class SlowEngine(TrackingEngine):
        def __init__(self):
            super().__init__()
            self.entered = threading.Event()
            self.proceed = threading.Event()

        def get(self, name):
            self.entered.set()
            assert self.proceed.wait(3)
            return super().get(name)

    models = SlowEngine()
    app = make_app(tmp_path, models)
    release_started = threading.Event()
    monkeypatch.setattr(app.state.vts.summary, "busy", lambda: release_started.set() or False)

    async def loading():
        return models.entered.is_set()

    async def disabling():
        return release_started.is_set()

    async def exercise():
        async with connected(app) as client:
            await wait_for(loading)
            release_started.clear()
            update = asyncio.create_task(client.post("/api/processing", json={"enabled": False}))
            try:
                await wait_for(disabling)
                assert not models.unloaded
            finally:
                models.proceed.set()
            assert (await update).status_code == 200
            assert models.loaded == models.unloaded == ["large-v3-turbo"]
            assert models.cached == {}

    run_test(exercise())


@pytest.mark.parametrize("mode", ["invalid", None, True, 1, []])
def test_invalid_session_mode_returns_422(tmp_path, mode):
    app = make_app(tmp_path, TrackingEngine())

    async def exercise():
        async with connected(app) as client:
            response = await client.post("/api/session/start", json={**SOURCES, "mode": mode})
            assert response.status_code == 422
            assert list((tmp_path / "recordings").iterdir()) == []

    run_test(exercise())


def test_record_session_skips_gpu_probe_even_after_manual_low_power_override(tmp_path, monkeypatch, low_power):
    models = TrackingEngine()
    probes = []
    monkeypatch.setattr(guard, "gpu_memory", lambda: probes.append(True))
    app = make_app(tmp_path, models)
    sleep_updates = []
    monkeypatch.setattr(app.state.vts.sleep_guard, "update", sleep_updates.append)

    async def loaded():
        return models.loaded == ["large-v3-turbo"]

    async def exercise():
        async with connected(app) as client:
            default = await client.post("/api/session/start", json=SOURCES)
            live = await client.post("/api/session/start", json={**SOURCES, "mode": "live"})
            for response in (default, live):
                assert response.status_code == 409
                assert response.json()["detail"] == PROCESSING_OFF
            assert (await client.get("/api/guard/status")).json()["gpu_memory"] is None
            started = await client.post("/api/session/start", json={**SOURCES, "mode": "record"})
            assert started.status_code == 200
            assert started.json()["started"]
            assert models.loaded == []
            response = await client.post("/api/processing", json={"enabled": True})
            assert response.status_code == 200
            assert response.json() == {"enabled": True, "auto": False}
            await wait_for(loaded)
            session = (await client.get("/api/status")).json()["session"]
            assert session["active"] and session["mode"] == "record"
            assert (await client.get("/api/guard/status")).json()["gpu_memory"] is None
            assert (await client.get("/api/llm/status")).status_code == 200
            assert probes == []
            assert sleep_updates[-1] is True
            assert (await client.post("/api/session/stop")).status_code == 200
            assert sleep_updates[-1] is False
            metadata = tmp_path / "recordings" / started.json()["session_id"] / "meta.json"
            assert json.loads(metadata.read_text(encoding="utf-8"))["mode"] == "record"

    run_test(exercise())


def test_processing_off_rejects_processing_jobs_without_creating_files(tmp_path, low_power):
    app = make_app(tmp_path, TrackingEngine())
    recordings = tmp_path / "recordings"
    session_id = "meeting_2026-01-01_00-00-00"
    folder = recordings / session_id
    folder.mkdir()
    transcript = folder / "transcript.txt"
    transcript.write_text("Зміст зустрічі", encoding="utf-8")

    async def exercise():
        async with connected(app) as client:
            endpoints = [
                ("/api/jobs/upload", {"files": {"file": ("audio.wav", b"RIFF", "audio/wav")}}),
                (f"/api/jobs/session/{session_id}", {}),
                ("/api/jobs/summary", {"json": {"session_id": session_id, "file": transcript.name}}),
                ("/api/jobs/summary/upload", {"files": {"file": ("summary.txt", b"text", "text/plain")}}),
                ("/api/jobs/job-test/resume", {}),
                (f"/api/sessions/{session_id}/resume", {}),
            ]
            for endpoint, data in endpoints:
                response = await client.post(endpoint, **data)
                assert response.status_code == 409, endpoint
            assert (await client.get("/api/jobs")).json()["jobs"] == []
            assert set(recordings.rglob("*")) == {folder, transcript}

    run_test(exercise())
