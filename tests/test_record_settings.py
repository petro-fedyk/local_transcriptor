import json

import pytest

from voice_to_speech.config import SettingsError, SettingsStore


@pytest.mark.parametrize("legacy_value", [False, True, "invalid"])
def test_loading_legacy_settings_preserves_other_values(tmp_path, legacy_value):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"live_transcription": legacy_value, "language": "en", "auto_hq": True}))

    store = SettingsStore(path)
    settings = store.snapshot()
    assert not hasattr(settings, "live_transcription")
    assert settings.language == "en"
    assert settings.auto_hq is True

    store.update({"glossary": "Voice to Speech"})
    persisted = json.loads(path.read_text())
    assert "live_transcription" not in persisted
    assert persisted["language"] == "en"
    assert persisted["auto_hq"] is True
    assert persisted["glossary"] == "Voice to Speech"


@pytest.mark.parametrize("value", [False, True])
def test_updating_removed_setting_leaves_existing_settings_intact(tmp_path, value):
    path = tmp_path / "settings.json"
    store = SettingsStore(path)
    expected = store.update({"auto_hq": True})
    persisted = path.read_bytes()

    with pytest.raises(SettingsError, match="Невідомий параметр"):
        store.update({"live_transcription": value, "auto_hq": False})

    assert store.snapshot() == expected
    assert path.read_bytes() == persisted
