"""Download names are presentation metadata; stored paths stay unchanged."""

import json

import httpx
import pytest

from voice_to_speech.server import download_name
from test_server import make_app, run_test


UPLOAD_ID = "upload_2026-11-28_17-43-27_187917"


@pytest.mark.parametrize(("filename", "kind"), [
    ("transcript.txt", "transcript.txt"),
    ("transcript.srt", "subtitles.srt"),
    ("transcript_hq.txt", "transcript_hq.txt"),
    ("transcript_hq.srt", "subtitles_hq.srt"),
    ("transcript_hq.partial.txt", "transcript_hq_partial.txt"),
    ("summary.md", "summary.md"),
    ("summary_source.txt", "summary_source.txt"),
    ("summary_input.md", "input.md"),
    ("summary_input.srt", "input.srt"),
    ("summary_input.txt", "input.txt"),
    ("original.m4a", "original.m4a"),
    ("system.wav", "system.wav"),
    ("microphone.wav", "microphone.wav"),
])
def test_upload_download_kinds(filename, kind):
    meta = {"original_filename": "25_11.m4a"}
    assert download_name(UPLOAD_ID, meta, filename) == f"25_11_{kind}"
    assert meta == {"original_filename": "25_11.m4a"}


def test_summary_upload_name():
    sid = "summary_2026-11-28_17-43-27_187917"
    meta = {"original_filename": "Project notes.v2.md"}
    assert download_name(sid, meta, "summary.md") == "Project_notes_v2_summary.md"
    assert download_name(sid, meta, "summary_input.md") == "Project_notes_v2_input.md"


def test_meeting_name_drops_seconds_and_ignores_original_filename():
    sid = "meeting_2026-11-28_17-43-27_187917"
    assert download_name(sid, {"original_filename": "ignored.wav"}, "summary.md") == (
        "meeting_2026-11-28_17-43_summary.md"
    )


@pytest.mark.parametrize(("original", "stem"), [
    ("Зустріч Єгор.m4a", "Zustrich_Yehor"),
    ("Москва Эхо.m4a", "Moskva_Ekho"),
    ("--__ hello...world !!!__.mp3", "hello_world"),
    ("folder/25_11.m4a", "25_11"),
    ("a" * 80 + ".wav", "a" * 60),
    ("a" * 59 + "_more.wav", "a" * 59),
])
def test_sanitized_stems(original, stem):
    assert download_name(UPLOAD_ID, {"original_filename": original}, "transcript.txt") == (
        f"{stem}_transcript.txt"
    )


@pytest.mark.parametrize("meta", [
    {}, {"original_filename": ""}, {"original_filename": "💬?!__--.wav"},
    {"original_filename": None}, {"original_filename": 123}, None, [],
])
def test_empty_or_invalid_stem_falls_back_to_session_date(meta):
    assert download_name(UPLOAD_ID, meta, "summary.md") == "2026-11-28_summary.md"


def test_unknown_file_keeps_plain_filename():
    assert download_name(UPLOAD_ID, {"original_filename": "25_11.m4a"}, "notes.json") == "notes.json"


def test_api_download_names_and_opt_in_attachment(tmp_path):
    async def run():
        app = make_app(tmp_path)
        folder = tmp_path / "recordings" / UPLOAD_ID
        folder.mkdir()
        (folder / "meta.json").write_text(
            json.dumps({"original_filename": "Зустріч Єгор.m4a"}), encoding="utf-8"
        )
        contents = {
            "transcript.txt": "Транскрипція", "transcript_hq.txt": "Якісна транскрипція",
            "summary.md": "# Підсумок", "summary_source.txt": "Текст без дублів",
            "original.m4a": "audio placeholder",
        }
        for name, content in contents.items():
            (folder / name).write_text(content, encoding="utf-8")

        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://localhost:8765"
            ) as client:
                response = await client.get("/api/sessions")
                assert response.status_code == 200
                session = next(item for item in response.json()["sessions"] if item["id"] == UPLOAD_ID)
                files = {item["name"]: item for item in session["files"]}
                assert files.keys() == contents.keys()
                for name, item in files.items():
                    assert item["download_name"] == f"Zustrich_Yehor_{name}"
                    assert item["url"] == f"/recordings/{UPLOAD_ID}/{name}"

                response = await client.get("/api/summary/sources")
                assert response.status_code == 200
                sources = response.json()["sources"]
                assert {item["file"] for item in sources} == {"transcript.txt", "transcript_hq.txt"}
                for source in sources:
                    assert source["download_name"] == f"Zustrich_Yehor_{source['file']}"
                    assert source["summary_download_name"] == "Zustrich_Yehor_summary.md"
                    assert source["summary_source_download_name"] == "Zustrich_Yehor_summary_source.txt"

                url = files["transcript.txt"]["url"]
                for query in ("", "?download=0"):
                    response = await client.get(url + query)
                    assert response.status_code == 200
                    assert "content-disposition" not in response.headers
                    assert response.text == contents["transcript.txt"]
                response = await client.get(url + "?download=1")
                assert response.status_code == 200
                assert response.text == contents["transcript.txt"]
                disposition = response.headers["content-disposition"]
                assert disposition.startswith("attachment;")
                assert 'filename="Zustrich_Yehor_transcript.txt"' in disposition
                assert "filename*=UTF-8''Zustrich_Yehor_transcript.txt" in disposition
                assert "content-disposition" not in (await client.get("/static/index.html?download=1")).headers
                assert (await client.get(f"/recordings/{UPLOAD_ID}/missing.txt?download=1")).status_code == 404

        assert {path.name for path in folder.iterdir()} == {*contents, "meta.json"}
        for name, content in contents.items():
            assert (folder / name).read_text(encoding="utf-8") == content

    run_test(run())
