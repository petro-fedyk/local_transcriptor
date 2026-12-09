import json
import wave

import pytest

from test_pipeline import FakeCapture, FakeEngine, FakeSegmenter, SettingsBox, wait_for
from voice_to_speech.jobs import JobQueue
from voice_to_speech.live import LiveSession


@pytest.mark.parametrize("header_only", [False, True], ids=["no-transcript", "header-only"])
def test_hq_transcribes_both_tracks_of_record_only_session(tmp_path, header_only):
    settings = SettingsBox(echo_dedupe=False)
    engine = FakeEngine()
    live = LiveSession(tmp_path, settings, engine, FakeCapture, FakeSegmenter)

    try:
        session_id, started = live.start(system=True, mic=True, mode="record")
        assert started
        assert live.stop() == (session_id, True)
    finally:
        live.shutdown(2)

    folder = tmp_path / session_id
    for filename in ("system.wav", "microphone.wav"):
        with wave.open(str(folder / filename), "rb") as audio:
            assert audio.getnframes() == 8000

    original = folder / "transcript.txt"
    header = original.read_text(encoding="utf-8")
    assert header.startswith("Транскрипція: ")
    assert header.splitlines()[1:] == [""]
    if not header_only:
        original.unlink()

    queue = JobQueue(tmp_path, settings, engine)
    try:
        job = queue.enqueue_session_hq(session_id)
        wait_for(lambda: queue.list()[0]["finished_at"] is not None)
    finally:
        queue.shutdown(2)

    result = queue.list()[0]
    assert result["status"] == "done", result["error"]
    assert result["progress"] == 1.0
    for extension in ("txt", "srt"):
        output = (folder / f"transcript_hq.{extension}").read_text(encoding="utf-8")
        assert "[Система] system" in output
        assert "[Мікрофон] microphone" in output
    if header_only:
        assert original.read_text(encoding="utf-8") == header
    else:
        assert not original.exists()
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["mode"] == "record"
    assert meta["job"]["id"] == job["id"]
