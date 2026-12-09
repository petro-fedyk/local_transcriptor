import json
import os
from types import SimpleNamespace

import pytest

from voice_to_speech.config import Settings, SettingsError, SettingsStore, validate_settings
from voice_to_speech.resources import Governor
from voice_to_speech.jobs import JobQueue
from voice_to_speech.summary import SummaryManager
from test_resources import FakeClock, FakeHost
from test_pipeline import FakeEngine, SettingsBox, wait_for, wav_file


@pytest.mark.parametrize(("patch", "message"), [
    ({"cpu_ceiling_pct": 29}, "Стеля CPU"),
    ({"gpu_ceiling_pct": 96}, "Стеля GPU"),
    ({"cpu_share_gpu_pct": 9}, "режиму GPU"),
    ({"cpu_share_hybrid_pct": 101}, "режиму HYBRID"),
    ({"cpu_share_cpu_pct": True}, "режиму CPU"),
    ({"emergency_cpu_pct": 49}, "Аварійний поріг CPU"),
    ({"emergency_gpu_pct": 101}, "Аварійний поріг GPU"),
    ({"emergency_ram_pct": 90.0}, "Аварійний поріг RAM"),
    ({"emergency_samples": 31}, "послідовних вимірів"),
    ({"summary_device": "NPU"}, "Пристрій для підсумків"),
    ({"hq_device": "HYBRID"}, "Пристрій для якісної транскрипції"),
    ({"llm_threads": -1}, "потоків"),
    ({"llm_threads": (os.cpu_count() or 1) + 1}, "потоків"),
    ({"summary_during_live": 1}, "Паралельний підсумок"),
])
def test_resource_settings_validation(patch, message):
    with pytest.raises(SettingsError, match=message):
        validate_settings(patch)


def test_resource_settings_persistence_round_trip(tmp_path):
    path = tmp_path / "settings.json"
    store = SettingsStore(path)
    expected = {
        "cpu_ceiling_pct": 65, "gpu_ceiling_pct": 75,
        "cpu_share_gpu_pct": 25, "cpu_share_hybrid_pct": 60, "cpu_share_cpu_pct": 45,
        "emergency_cpu_pct": 98, "emergency_gpu_pct": 100, "emergency_ram_pct": 85,
        "emergency_samples": 4, "summary_device": "HYBRID", "hq_device": "CPU",
        "llm_threads": 3, "summary_during_live": True,
    }
    updated = store.update(expected)
    assert {key: getattr(updated, key) for key in expected} == expected
    assert SettingsStore(path).snapshot() == updated
    assert json.loads(path.read_text())["summary_device"] == "HYBRID"


def test_governor_reads_runtime_limits_and_emergency_values(tmp_path):
    clock = FakeClock()
    host = FakeHost(clock)
    store = SettingsStore(tmp_path / "settings.json")
    governor = Governor(host, clock=clock, start_thread=False, settings_store=store)
    store.update({"cpu_ceiling_pct": 40, "cpu_share_cpu_pct": 25,
                  "gpu_ceiling_pct": 50, "emergency_cpu_pct": 50,
                  "emergency_gpu_pct": 100, "emergency_ram_pct": 100,
                  "emergency_samples": 1})
    governor._fresh_cpu = lambda: (host.system_pct, host.ours_pct)
    governor.admission("whisper")
    assert governor.cpu.allowed == 25
    governor.job_started("test", device="GPU")
    host.gpu_value = {"util_pct": 90, "used_mb": 1000, "total_mb": 4000, "free_mb": 3000}
    host.system_pct = 70
    host.advance(6)
    governor.tick()
    host.advance(2)
    governor.tick()
    assert governor.gpu_pacer.power == pytest.approx(.64)
    assert governor.emergency_stop() and "процесор" in governor.emergency_stop()
    assert governor.snapshot()["cpu_ceiling_pct"] == 40
    assert governor.snapshot()["gpu_ceiling_pct"] == 50


def test_governor_forced_devices_for_summary_and_hq(tmp_path):
    clock = FakeClock()
    host = FakeHost(clock)
    store = SettingsStore(tmp_path / "settings.json")
    governor = Governor(host, clock=clock, start_thread=False, settings_store=store)
    governor._fresh_cpu = lambda: (10, 0)
    store.update({"summary_device": "GPU", "hq_device": "CPU"})
    governor.admission("llm")
    assert governor.planned_device() == "GPU"
    governor.admission("whisper")
    assert governor.planned_device() == "CPU"
    store.update({"summary_device": "HYBRID", "hq_device": "GPU"})
    governor.admission("llm")
    assert governor.planned_device() == "HYBRID"
    governor.admission("whisper")
    assert governor.planned_device() == "GPU"


def test_summary_during_live_skips_wait_and_model_release(tmp_path):
    store = SettingsStore(tmp_path / "settings.json")
    store.update({"summary_during_live": True})
    released = []
    manager = SummaryManager.__new__(SummaryManager)
    manager.gpu_busy = lambda: "Очікує завершення запису"
    manager.gpu_release = lambda: released.append(True)
    manager.settings_store = store
    assert manager._wait_gpu({"_cancel": SimpleNamespace(wait=lambda _: pytest.fail("should not wait"))}) is None
    assert released == []


class DeviceEngine(FakeEngine):
    def __init__(self):
        super().__init__()
        self.device_calls = []

    def get(self, name, device=None):
        self.device_calls.append((name, device))
        self.handle.device = device or "auto"
        return self.handle


def test_hq_device_override_reaches_whisper_model_loader(tmp_path):
    store = SettingsBox(hq_device="CPU")
    engine = DeviceEngine()
    queue = JobQueue(tmp_path, store, engine)
    source = tmp_path / "upload_settings" / "original.wav"
    wav_file(source)
    queue.enqueue_upload("upload_settings", source, "sample.wav")
    wait_for(lambda: queue.list()[0]["status"] == "done")
    queue.shutdown(2)
    assert engine.device_calls == [("large-v3", "cpu")]
