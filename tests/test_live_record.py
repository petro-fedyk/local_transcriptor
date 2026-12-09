from datetime import datetime
import json
import wave

import numpy as np
import pytest

from test_pipeline import FakeEngine, FakeSegmenter, SettingsBox
from voice_to_speech.live import LiveSession


class ManualCapture:
    def __init__(self, source, device, on_block):
        self.source = source
        self.device = device
        self.on_block = on_block
        self.running = False

    def start(self):
        self.running = True

    def stop(self):
        self.running = False

    def send(self, samples, arrival):
        self.on_block(self.source, samples, arrival)


def unexpected_call(*args, **kwargs):
    pytest.fail("Record-only sessions must not start transcription")


def test_record_mode_keeps_audio_and_finishes_synchronously(tmp_path):
    settings = SettingsBox(auto_hq=True)
    engine = FakeEngine()
    engine.get = engine.transcribe_live = unexpected_call
    states = []
    live = LiveSession(tmp_path, settings, engine, ManualCapture, unexpected_call,
                       lambda event: states.append(live.snapshot()) if event["type"] == "status" else None,
                       enqueue_hq=unexpected_call)
    assert live.snapshot()["mode"] is None
    sid, started = live.start(mode="record")
    assert started and live.snapshot()["mode"] == "record"
    assert live.snapshot()["backlog"] == 0
    session = live._session
    assert session["worker"] is None
    start = session["mono_start"]
    capture = session["captures"]["system"]
    capture.send(np.full(800, .5), start + .05)
    streams = session["wavs"]["system"]

    live.set_sources(False, True)
    assert not capture.running
    capture.send(np.full(800, 1), start + .1)
    mic = session["captures"]["mic"]
    mic.send(np.full(800, -.5), start + .55)

    settings.value.system_source = "different-monitor"
    live.set_sources(True, False)
    assert not mic.running
    replacement = session["captures"]["system"]
    assert replacement is not capture
    assert replacement.device == "different-monitor" and replacement.running
    replacement.send(np.full(800, .25), start + 1.05)
    assert live.snapshot()["mode"] == "record"
    assert not session["segmenters"]

    assert live.stop() == (sid, True)
    assert not replacement.running
    assert not session["wavs"]
    assert all(stream._file is None if isinstance(stream, wave.Wave_write) else stream.closed
               for stream in streams)
    assert states[-1] == live.snapshot()
    assert not states[-1]["active"] and not states[-1]["finishing"]

    folder = tmp_path / sid
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["mode"] == "record" and meta["ended_at"]
    assert meta["sources"] == {"system": True, "mic": True}
    started_at = datetime.fromisoformat(meta["started_at"])
    assert (folder / "transcript.txt").read_text(encoding="utf-8") == (
        f"Транскрипція: {started_at:%Y-%m-%d %H:%M:%S}\n\n"
    )
    with wave.open(str(folder / "system.wav")) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000)
        assert wav.getnframes() == 16800
        np.testing.assert_array_equal(
            np.frombuffer(wav.readframes(16800), dtype="<i2"),
            np.r_[np.full(800, 16383), np.zeros(15200), np.full(800, 8191)],
        )
    with wave.open(str(folder / "microphone.wav")) as wav:
        assert wav.getnframes() == 8800
        np.testing.assert_array_equal(
            np.frombuffer(wav.readframes(8800), dtype="<i2"),
            np.r_[np.zeros(8000), np.full(800, -16383)],
        )
    live.shutdown()


@pytest.mark.parametrize("mode", ["live", "record"])
def test_levels_are_clipped_rounded_and_ordered_in_both_modes(tmp_path, mode):
    settings = SettingsBox()
    engine = FakeEngine()
    events = []
    live = LiveSession(tmp_path, settings, engine, ManualCapture, FakeSegmenter, events.append)
    sid, _ = live.start(system=True, mic=True, mode=mode)
    session = live._session
    start = session["mono_start"]
    system = session["captures"]["system"]
    mic = session["captures"]["mic"]
    system.send(np.array([]), start)
    peaks = [.1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0]
    system.send(np.repeat(peaks, 800), start + .5)
    mic.send(-np.repeat(peaks[::-1], 800), start + .5)
    samples = np.zeros(1601)
    samples[[0, 1599, 1600]] = [-.1236, -1.2, .0544]
    system.send(samples, start + .5 + len(samples) / 16000)
    assert live.stop() == (sid, True)
    live.shutdown()

    assert live.snapshot()["mode"] == mode
    assert engine.calls == (["vts-live"] * 3 if mode == "live" else [])
    assert [event for event in events if event["type"] == "level"] == [
        {"type": "level", "session_id": sid, "source": "system", "peaks": peaks},
        {"type": "level", "session_id": sid, "source": "mic", "peaks": peaks[::-1]},
        {"type": "level", "session_id": sid, "source": "system", "peaks": [.124, 1.0, .054]},
    ]


@pytest.mark.parametrize("mode", [None, "", "hq", True, [], {}])
def test_start_rejects_invalid_mode_before_creating_session(tmp_path, mode):
    live = LiveSession(tmp_path, SettingsBox(), FakeEngine(), unexpected_call, unexpected_call,
                       broadcast=unexpected_call)
    with pytest.raises(ValueError, match="live або record"):
        live.start(mode=mode)
    assert live.snapshot()["id"] is None
    assert not list(tmp_path.iterdir())
