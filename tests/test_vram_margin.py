from contextlib import nullcontext

import pytest

from voice_to_speech import engine, guard


@pytest.mark.parametrize("override,expected", [(None, 820), ("-10", 820), ("800", 820), ("950", 950)])
def test_required_free_vram_mb(monkeypatch, override, expected):
    if override is None:
        monkeypatch.delenv("VTS_VRAM_RESERVE_MB", raising=False)
    else:
        monkeypatch.setenv("VTS_VRAM_RESERVE_MB", override)
    assert guard.required_free_vram_mb(4096) == expected


def test_invalid_vram_override_uses_percentage(monkeypatch, caplog):
    monkeypatch.setenv("VTS_VRAM_RESERVE_MB", "invalid")
    assert guard.required_free_vram_mb(4096) == 820
    assert "VTS_VRAM_RESERVE_MB" in caplog.text


@pytest.mark.parametrize("free_mb,expected_device", [(1669, "cpu"), (1670, "cuda")])
def test_whisper_reserves_twenty_percent_after_loading(monkeypatch, free_mb, expected_device):
    monkeypatch.delenv("VTS_VRAM_RESERVE_MB", raising=False)
    monkeypatch.setattr(guard, "gpu_memory", lambda: {"total_mb": 4096, "free_mb": free_mb})
    manager = engine.ModelManager(device="cuda")
    monkeypatch.setattr(manager, "_load", lambda name, device: object())

    warning = pytest.warns(RuntimeWarning, match="робочого столу") if expected_device == "cpu" else nullcontext()
    with warning:
        assert manager.get("large-v3-turbo").device == expected_device
