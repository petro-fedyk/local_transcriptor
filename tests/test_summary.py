import hashlib
import json
import io
from pathlib import Path
import stat
import threading
import time
from urllib import error

import pytest

from voice_to_speech.config import Config
from voice_to_speech.summary import (LlamaServer, Row, SummaryManager, _clean_summary, _note, chunk_rows,
                                     dedupe_rows, format_rows, parse_transcript, summarize)


def wait_for(manager, job_id, status, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = manager.get(job_id)
        if job["status"] == status:
            return job
        time.sleep(.02)
    pytest.fail(f"job did not become {status}: {manager.get(job_id)}")


def test_parse_formats():
    live = parse_transcript("Транскрипція: зустріч\n[00:00:01] [Система] Привіт (uk)\n[00:00:02] [Мікрофон] Так (en)\n", "transcript.txt")
    assert live == [Row(1, None, "system", "Привіт"), Row(2, None, "mic", "Так")]
    hq = parse_transcript("[00:00:01.100 - 00:00:02.500] [Система] Перше\n[00:00:03.000 - 00:00:04.000] Без мітки", "transcript_hq.txt")
    assert hq == [Row(1.1, 2.5, "system", "Перше"), Row(3, 4, None, "Без мітки")]
    srt = parse_transcript("1\n00:00:01,000 --> 00:00:04,000\n[Система] Перший\nрядок\n\n2\n00:00:05,000 --> 00:00:06,000\nДругий\n", "uploaded.srt")
    assert srt == [Row(1, 4, "system", "Перший рядок"), Row(5, 6, None, "Другий")]
    plain = parse_transcript("Один абзац.\nЩе рядок.\n\nДругий абзац.", "summary_input.md")
    assert plain == [Row(None, None, None, "Один абзац.\nЩе рядок."), Row(None, None, None, "Другий абзац.")]


def test_dedupe_full_partial_boundary_and_time():
    rows = [
        Row(1, 3, "system", "Ми обговорили запуск нового продукту"),
        Row(2, 4, "mic", "Ми обговорили запуск нового продукту"),
        Row(4, 7, "mic", "Ми обговорили запуск нового продукту і вирішили почати завтра та запросити команду на обговорення плану"),
        Row(20, 22, "mic", "Ми обговорили запуск нового продукту"),
        Row(24, 26, "system", "Тепер поговорімо про бюджет проекту"),
        Row(27, 29, "system", "поговорімо про бюджет проекту і строки виконання"),
    ]
    result = dedupe_rows(rows)
    assert result[0] == rows[0]
    assert len(result) == 5
    assert "вирішили почати завтра" in result[1].text
    assert result[2] == rows[3]
    assert result[4].text.startswith("і строки")
    assert format_rows([result[0]]).startswith("[00:00:01] [Система]")
    assert dedupe_rows([Row(None, None, None, "Повтор"), Row(None, None, None, "Повтор")]) == [Row(None, None, None, "Повтор")] * 2


def test_partial_echo_requires_time_overlap():
    system = Row(0, 2, "system", "обговорили новий важливий план сьогодні")
    mic = Row(4, 6, "mic", "обговорили новий важливий план сьогодні та додали бюджет і строки закупівель відповідальних осіб графік перевірок звітності ризиків запуску")
    assert dedupe_rows([system, mic]) == [system, mic]


def test_chunk_rows_respects_size_and_order():
    rows = [Row(i, None, "system", f"Рядок {i} " + "слово " * 8) for i in range(8)]
    chunks = chunk_rows(rows, max_chars=130)
    assert [row for chunk in chunks for row in chunk] == rows
    assert all(len(format_rows(chunk)) <= 130 for chunk in chunks)
    long = chunk_rows([Row(None, None, None, "Слово " * 40)], max_chars=50)
    assert all(len(format_rows(chunk)) <= 50 for chunk in long)
    timed = chunk_rows([Row(1, None, "system", "Слово " * 40)], max_chars=50)
    assert all(len(format_rows(chunk)) <= 50 for chunk in timed)


@pytest.mark.parametrize("source", [None, "system"])
def test_chunk_rows_splits_unbroken_tokens_at_capacity(source):
    row = Row(1 if source else None, None, source, "а" * 29)
    max_chars = len(format_rows([Row(row.start, None, source, "а" * 10)]))
    chunks = chunk_rows([row], max_chars=max_chars)
    assert [len(format_rows(chunk)) for chunk in chunks] == [
        max_chars, max_chars, max_chars - 1,
    ]
    pieces = [piece for chunk in chunks for piece in chunk]
    assert "".join(piece.text for piece in pieces) == row.text
    assert all(piece.start == row.start and piece.source == source for piece in pieces)


def test_chunk_rows_counts_embedded_and_trailing_newlines():
    rows = [Row(1, 2, "mic", "Рядок\nЩе рядок\n\n"), Row(None, None, None, "Далі")]
    max_chars = len(format_rows(rows)) - 1
    assert chunk_rows(rows, max_chars=max_chars) == [[rows[0]], [rows[1]]]
    assert chunk_rows(rows, max_chars=max_chars + 1) == [rows]


def test_chunk_rows_rejects_budget_without_space_for_text():
    row = Row(1, None, "system", "а")
    max_chars = len(format_rows([row]))
    assert chunk_rows([row], max_chars=max_chars) == [[row]]
    with pytest.raises(ValueError):
        chunk_rows([row], max_chars=max_chars - 1)


def note(title, summary, decisions=None, tasks=None, questions=None):
    return {"title": title, "summary": summary, "points": [], "facts": [], "decisions": decisions or [],
            "tasks": tasks or [], "open_questions": questions or []}


def test_summarize_renders_exact_markdown_from_json(monkeypatch):
    responses = [note("План", "Обговорили план.", ["Погодили план."],
                      [{"who": "Олена", "what": "підготувати звіт", "due": "до п'ятниці"},
                       {"who": "", "what": "перевірити цифри", "due": ""}]),
                 note("Бюджет", "Оцінили бюджет.", questions=["Який ліміт?"])]
    calls = []
    def chat(messages, max_tokens, temperature=.3, schema=None):
        calls.append((schema, max_tokens))
        return json.dumps({"overview": ["План і бюджет."]} if "overview" in schema["properties"] else responses.pop(0))
    rows = [Row(1, 4, "system", "План"), Row(65, 80, "system", "Бюджет")]
    monkeypatch.setattr("voice_to_speech.summary.chunk_rows", lambda value: [[value[0]], [value[1]]])
    output = summarize(rows, chat, lambda *_: None, lambda: False, {})
    assert output == ("# Підсумок зустрічі\n\n## Коротко\n- План і бюджет.\n\n"
                      "## Теми\n### План (00:00–00:00)\nОбговорили план.\n\n"
                      "### Бюджет (00:01–00:01)\nОцінили бюджет.\n\n"
                      "## Рішення\n- Погодили план.\n\n"
                      "## Завдання\n- [ ] Олена — підготувати звіт — до п'ятниці\n"
                      "- [ ] перевірити цифри\n\n## Відкриті питання\n- Який ліміт?")
    assert [max_tokens for _, max_tokens in calls] == [2500, 2500, 1200]
    assert all(schema for schema, _ in calls)


def test_summarize_merges_adjacent_topics_and_dedupes():
    rows = [Row(1, 10, None, "A " * 1200), Row(20, 30, None, "B " * 1200)]
    responses = [note("Закупівля обладнання", "Знайшли варіанти.", ["Порівняти пропозиції."],
                      [{"who": "Іра", "what": "зібрати ціни", "due": ""}], ["Коли замовляти?"]),
                 note("Закупівля обладнання", "Перевірили ціни.", ["Порівняти пропозиції!"],
                      [{"who": "Іра", "what": "зібрати ціни", "due": ""}], ["Коли замовляти?"])]
    def chat(messages, max_tokens, temperature=.3, schema=None):
        return json.dumps({"overview": ["Обговорили закупівлю."]} if "overview" in schema["properties"] else responses.pop(0))
    output = summarize(rows, chat, lambda *_: None, lambda: False, {})
    assert not responses
    assert output.count("### Закупівля обладнання") == 1
    assert "Знайшли варіанти. Перевірили ціни." in output
    assert output.count("- Порівняти пропозиції.") == 1
    assert output.count("- [ ] Іра — зібрати ціни") == 1
    assert output.count("- Коли замовляти?") == 1


def test_summarize_merges_and_renders_points_and_facts(monkeypatch):
    rows = [Row(1, 10, None, "Перша частина"), Row(20, 30, None, "Друга частина")]
    monkeypatch.setattr("voice_to_speech.summary.chunk_rows", lambda value: [[value[0]], [value[1]]])
    responses = [
        {**note("Закупівля обладнання", "Знайшли варіанти."),
         "points": ["Запропонували закупити ноутбуки."],
         "facts": ["Бюджет 120 000 грн."]},
        {**note("Закупівля обладнання", "Порівняли постачальників."),
         "points": ["Запропонували закупити ноутбуки.", "Порівняли гарантії постачальників."],
         "facts": ["Бюджет 120 000 грн.", "Поставка 12 грудня."]},
    ]

    def chat(messages, max_tokens, temperature=.3, schema=None):
        return json.dumps({"overview": ["Обговорили закупівлю."]} if "overview" in schema["properties"] else responses.pop(0))

    output = summarize(rows, chat, lambda *_: None, lambda: False, {})
    topics = output.split("## Теми\n", 1)[1].split("\n\n## Рішення", 1)[0]
    assert topics == ("### Закупівля обладнання (00:00–00:00)\n"
                      "Знайшли варіанти. Порівняли постачальників.\n\n"
                      "- Запропонували закупити ноутбуки.\n"
                      "- Порівняли гарантії постачальників.\n\n"
                      "**Факти й цифри:**\n"
                      "- Бюджет 120 000 грн.\n"
                      "- Поставка 12 грудня.")


def test_merge_dedupes_facts_without_erasing_punctuation_in_numbers(monkeypatch):
    rows = [Row(1, 10, None, "Перша"), Row(20, 30, None, "Друга")]
    monkeypatch.setattr("voice_to_speech.summary.chunk_rows", lambda value: [[value[0]], [value[1]]])
    responses = [
        {**note("Бюджет проєкту", "Оцінили."),
         "facts": ["Бюджет 100 тис. грн.", "Зміна 1,2 відсотка.", "Зміна -4 градуси."]},
        {**note("Бюджет проєкту", "Переоцінили."),
         "facts": ["БЮДЖЕТ\t100 тис.   грн.!:;", "Бюджет 200 тис. грн.",
                   "Зміна 1 2 відсотка.", "Зміна 4 градуси.", "Зміна 4 градуси?"]},
    ]
    def chat(messages, max_tokens, temperature=.3, schema=None):
        return json.dumps({"overview": ["Бюджет."]} if "overview" in schema["properties"] else responses.pop(0))
    output = summarize(rows, chat, lambda *_: None, lambda: False, {})
    facts = output.split("**Факти й цифри:**\n", 1)[1].split("\n\n", 1)[0]
    assert facts.splitlines() == [
        "- Бюджет 100 тис. грн.",
        "- Зміна 1,2 відсотка.",
        "- Зміна -4 градуси.",
        "- Бюджет 200 тис. грн.",
        "- Зміна 1 2 відсотка.",
        "- Зміна 4 градуси.",
        "- Зміна 4 градуси?",
    ]


def test_reply_without_detailed_fields_is_retried():
    calls = []
    def chat(messages, max_tokens, temperature=.3, schema=None):
        calls.append(temperature)
        if "overview" in schema["properties"]:
            return '{"overview": []}'
        legacy = {key: value for key, value in note("Тема", "Факт.").items() if key not in ("points", "facts")}
        return json.dumps(legacy if len(calls) == 1 else {**note("Тема", "Факт."), "points": ["Пункт."]})
    state = {}
    output = summarize([Row(None, None, None, "Факт")], chat, lambda *_: None, lambda: False, state)
    assert calls[:2] == [.3, .1]
    assert "- Пункт." in output and state["notes"]["0"]["points"] == ["Пункт."]


@pytest.mark.parametrize(("field", "limit"), [("points", 10), ("facts", 15)])
@pytest.mark.parametrize("invalid", [6, None, {"text": "Пункт"}, ["Пункт"]])
def test_reply_retries_non_string_items_even_beyond_limit(field, limit, invalid):
    calls = []
    valid = {**note("Тема", "Обговорили бюджет."), field: ["Бюджет переглянули."]}
    malformed = {**valid, field: ["Погодили витрати."] * limit + [invalid]}

    def chat(messages, max_tokens, temperature=.3, schema=None):
        if "overview" in schema["properties"]:
            return '{"overview": ["Огляд."]}'
        calls.append(temperature)
        return json.dumps(malformed if len(calls) == 1 else valid)

    state = {}
    output = summarize([Row(None, None, None, "Бюджет")], chat, lambda *_: None, lambda: False, state)
    assert calls == [.3, .1]
    assert state["notes"]["0"][field] == valid[field]
    assert "- Бюджет переглянули." in output


@pytest.mark.parametrize("strict", [False, True])
def test_note_caps_detailed_fields_and_drops_facts_without_context(strict):
    points = [f"Обговорили пропозицію {index}." for index in range(12)]
    facts = ["До голосування долучилося 6 учасників.", "Проєкт представить Єгор.",
             "Захід відбудеться у Львові."] + [f"Пропозиція {index} діє до грудня." for index in range(14)]
    value = {**note("Тема", "Обговорили пропозиції."), "points": points,
             "facts": ["6", "Два", "Єгор", "Львів"] + facts}
    parsed = _note(value, strict=strict)
    assert parsed["points"] == points[:10]
    assert parsed["facts"] == facts[:15]


@pytest.mark.parametrize("topic_count", [100, 300])
def test_overview_fits_budget_and_preserves_topic_titles(monkeypatch, topic_count):
    rows = [Row(i * 60, i * 60 + 30, None, f"Частина {i}") for i in range(topic_count)]
    titles = [hashlib.sha256(str(index).encode()).hexdigest()[:16] for index in range(topic_count)]
    responses = iter(note(title, "Довгий опис теми обговорення. " * 60) for title in titles)
    monkeypatch.setattr("voice_to_speech.summary.chunk_rows", lambda value: [[row] for row in value])
    overview_prompts = []

    def chat(messages, max_tokens, temperature=.3, schema=None):
        if "overview" in schema["properties"]:
            overview_prompts.append(messages[-1]["content"])
            return '{"overview": ["Огляд."]}'
        return json.dumps(next(responses))

    summarize(rows, chat, lambda *_: None, lambda: False, {})
    assert len(overview_prompts) == 1
    prompt = overview_prompts[0]
    assert prompt.startswith("Склади 3–6")
    assert len(prompt) <= 6000
    assert all(title in prompt for title in titles)
    if topic_count == 300:
        assert "Довгий опис теми обговорення." not in prompt


def test_invalid_json_retries_then_falls_back_and_strips_markup():
    calls = []
    def chat(messages, max_tokens, temperature=.3, schema=None):
        calls.append(temperature)
        return '{bad' if "title" in schema["properties"] else '{"overview": []}'
    output = summarize([Row(None, None, None, "**Факт**\nще факт")], chat,
                       lambda *_: None, lambda: False, {})
    assert calls == [.3, .1, .3]
    assert "### Частина 1\nФакт ще факт" in output
    assert output.endswith("## Відкриті питання\nНемає.")


def test_resume_current_format_skips_cached_chunk_and_older_format_restarts():
    rows = [Row(1, 2, None, "Факт")]
    calls = []
    def chat(messages, max_tokens, temperature=.3, schema=None):
        calls.append(schema)
        if "overview" in schema["properties"]:
            return "```json\n{\"overview\": [\"Факт.\"]}\n```"
        return "<think>hidden</think>" + json.dumps(note("Тема", "Факт."))
    state = {"format": 4, "notes": {"0": note("Кеш", "Кешований факт.")}}
    assert "### Кеш" in summarize(rows, chat, lambda *_: None, lambda: False, state)
    assert len(calls) == 1
    state = {"format": 3, "notes": {"0": note("Старий кеш", "Застарілий факт.")}}
    assert "### Тема" in summarize(rows, chat, lambda *_: None, lambda: False, state)
    assert state["format"] == 4 and isinstance(state["notes"]["0"], dict)
    assert len(calls) == 3


def test_clean_summary_removes_echoed_template_and_formats_brief():
    bad = """# Підсумок зустрічі

## Коротко
### Коротко (3–6 маркерів)
Зустріч була зосереджена на закупівлі обладнання. Команда порівняє пропозиції.

## Теми
### Перевірка пропозицій (00:00–00:06)
*   **Назва (00:00–00:06)**: Обговорення пропозицій постачальників.
*   **Опис:** Порівняли ціни.
"""
    result = _clean_summary(bad)
    assert "маркерів" not in result
    assert "**Назва" not in result
    assert "**Опис" not in result
    assert "### Коротко" not in result
    assert "- Зустріч була зосереджена на закупівлі обладнання." in result
    assert "- Команда порівняє пропозиції." in result
    assert "### Перевірка пропозицій (00:00–00:06)\nОбговорення пропозицій постачальників.\nПорівняли ціни." in result
    assert [line for line in result.splitlines() if line.startswith("## ")] == [
        "## Коротко", "## Теми", "## Рішення", "## Завдання", "## Відкриті питання",
    ]
    assert result.endswith("## Відкриті питання\nНемає.")


class FakeServer:
    started = 0
    entered = threading.Event()
    release = threading.Event()
    block = False

    def __init__(self, *_):
        self.model_used = "fake · CPU"

    def __enter__(self):
        type(self).started += 1
        return self

    def __exit__(self, *_):
        pass

    def stop(self):
        pass

    def chat(self, messages, max_tokens, temperature=.3, schema=None):
        type(self).entered.set()
        if type(self).block:
            type(self).release.wait(5)
        if "overview" in schema["properties"]:
            return json.dumps({"overview": ["Обговорили факти."]})
        return json.dumps(note("Факти", "Обговорили факти."))


def make_manager(tmp_path, busy=lambda: None, release=lambda: None, broadcast=lambda _: None):
    config = Config(data_dir=tmp_path)
    config.llm_server_path.parent.mkdir(parents=True)
    config.llm_server_path.touch()
    config.llm_model_path.parent.mkdir(parents=True)
    config.llm_model_path.touch()
    folder = config.recordings / "meeting_2026-01-01_00-00-00"
    folder.mkdir(parents=True)
    (folder / "transcript.txt").write_text("[00:00:01] [Система] Перша тема\n[00:00:02] [Мікрофон] Друга тема", encoding="utf-8")
    manager = SummaryManager(config.recordings, config, broadcast, busy, release, FakeServer)
    return manager, folder


def test_manager_complete_wait_and_invalid(tmp_path):
    gate = threading.Event()
    releases, events = [], []
    manager, folder = make_manager(tmp_path, lambda: "Очікує завершення запису" if not gate.is_set() else None, lambda: releases.append(1), events.append)
    try:
        with pytest.raises(ValueError):
            manager.enqueue(folder.name, "../secret.txt")
        job = manager.enqueue(folder.name, "transcript.txt")
        assert manager.enqueue(folder.name, "transcript.txt")["id"] == job["id"]
        wait_for(manager, job["id"], "running")
        gate.set()
        done = wait_for(manager, job["id"], "done")
        assert done["result_url"].endswith("/summary.md")
        assert (folder / "summary.md").is_file()
        assert (folder / "summary_source.txt").is_file()
        assert not (folder / "summary.partial.json").exists()
        assert releases and any(event.get("job", {}).get("status") == "done" for event in events)
        assert json.loads((folder / "meta.json").read_text())["summary_job"]["status"] == "done"
    finally:
        manager.shutdown()


def test_manager_cancel_and_resume(tmp_path):
    FakeServer.block = True
    FakeServer.entered.clear()
    FakeServer.release.clear()
    manager, folder = make_manager(tmp_path)
    try:
        job = manager.enqueue(folder.name, "transcript.txt")
        assert FakeServer.entered.wait(2)
        manager.cancel(job["id"])
        FakeServer.release.set()
        wait_for(manager, job["id"], "cancelled")
        assert (folder / "summary.partial.json").exists()
        FakeServer.block = False
        resumed = manager.resume(job["id"])
        wait_for(manager, resumed["id"], "done")
        assert not (folder / "summary.partial.json").exists()
    finally:
        FakeServer.block = False
        FakeServer.release.set()
        manager.shutdown()


def test_manager_restart_marks_interrupted_and_resumes(tmp_path):
    manager, folder = make_manager(tmp_path, lambda: "Очікує завершення запису")
    job = manager.enqueue(folder.name, "transcript.txt")
    wait_for(manager, job["id"], "running")
    manager.shutdown()
    meta = json.loads((folder / "meta.json").read_text())
    meta["summary_job"]["status"] = "running"
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    restarted = SummaryManager(manager.recordings, manager.config, lambda _: None, lambda: None, lambda: None, FakeServer)
    try:
        interrupted = restarted.get(job["id"])
        assert interrupted["status"] == "error"
        assert "перезапущено" in interrupted["error"]
        resumed = restarted.resume(job["id"])
        wait_for(restarted, resumed["id"], "done")
    finally:
        restarted.shutdown()


def test_status_missing_model_hint(tmp_path, monkeypatch):
    monkeypatch.delenv("VTS_LLAMA_SERVER", raising=False)
    monkeypatch.delenv("VTS_LLM_MODEL", raising=False)
    config = Config(data_dir=tmp_path)
    config.llm_server_path.parent.mkdir(parents=True)
    config.llm_server_path.touch()
    manager = SummaryManager(config.recordings, config, lambda _: None,
                             lambda: None, lambda: None, FakeServer)
    try:
        status = manager.status()
        assert status["ready"] is False
        assert status["model_found"] is False
        assert status["server_found"] is True
        assert status["hint"] == "Виконайте vts models удома, щоб завантажити модель підсумків."
    finally:
        manager.shutdown()


def test_llama_chat_retries_oom_response(tmp_path, monkeypatch):
    server = LlamaServer(tmp_path / "server", tmp_path / "model.gguf", tmp_path / "llm.log")
    server.port, server.key = 12345, "secret"
    attempts = []
    monkeypatch.setattr(server, "_start", lambda: attempts.append(server.ngl))

    class Response:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            pass
        def read(self):
            return '{"choices":[{"message":{"content":"Готово"}}]}'.encode()

    def urlopen(*_, **__):
        if not attempts:
            raise error.HTTPError("http://127.0.0.1", 500, "server error", {},
                                  io.BytesIO(b'{"error":"CUDA out of memory"}'))
        return Response()

    monkeypatch.setattr("voice_to_speech.summary.request.urlopen", urlopen)
    assert server.chat([{"role": "user", "content": "Привіт"}], 20) == "Готово"
    assert attempts == [20]


def test_status_exposes_runtime_cpu_hint(tmp_path, monkeypatch):
    hint = "Модель підсумків працює на CPU. CUDA backend unavailable (libcudart missing?)"
    monkeypatch.setattr(FakeServer, "hint", hint, raising=False)
    manager, folder = make_manager(tmp_path)
    try:
        job = manager.enqueue(folder.name, "transcript.txt")
        done = wait_for(manager, job["id"], "done")
        assert done["model_used"] == "fake · CPU"
        assert manager.status()["hint"] == hint
    finally:
        manager.shutdown()


def test_llama_chat_passes_schema_and_retries_json_object_on_400(tmp_path, monkeypatch):
    server = LlamaServer(tmp_path / "server", tmp_path / "model.gguf", tmp_path / "llm.log")
    server.port, server.key = 12345, "secret"
    payloads = []
    class Response:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            pass
        def read(self):
            return b'{"choices":[{"message":{"content":"{}"}}]}'
    def urlopen(req, **_):
        payloads.append(json.loads(req.data))
        if len(payloads) == 1:
            raise error.HTTPError(req.full_url, 400, "unsupported schema", {}, io.BytesIO(b"unsupported"))
        return Response()
    monkeypatch.setattr("voice_to_speech.summary.request.urlopen", urlopen)
    schema = {"type": "object", "properties": {"items": {"type": "array"}}}
    assert server.chat([{"role": "user", "content": "Привіт"}], 20, schema=schema) == "{}"
    assert payloads[0]["response_format"] == {"type": "json_schema", "json_schema": {"name": "meeting_summary", "schema": schema}}
    assert payloads[1]["response_format"] == {"type": "json_object", "schema": schema}


def test_llama_server_fake_script(tmp_path, monkeypatch):
    import socket
    monkeypatch.setattr("voice_to_speech.summary.guard.gpu_memory", lambda: {"total_mb": 4096, "free_mb": 4096})
    try:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
    except PermissionError:
        pytest.skip("sandbox blocks loopback sockets")
    script = tmp_path / "llama-server"
    script.write_text('''#!/usr/bin/env python3
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
if '--help' in sys.argv:
    print('--no-webui'); sys.exit(0)
if '--list-devices' in sys.argv:
    print('Available devices:\\n  CUDA0: Fake GPU (4096 MiB, 4096 MiB free)'); sys.exit(0)
print('load_tensors: offloaded 33/33 layers to GPU', flush=True)
open(sys.argv[sys.argv.index('-m') + 1] + '.args', 'w').write(' '.join(sys.argv[1:]))
key = sys.argv[sys.argv.index('--api-key') + 1]
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == '/health' else 404); self.end_headers()
    def do_POST(self):
        authorized = self.headers.get('Authorization') == 'Bearer ' + key
        self.send_response(200 if authorized else 401); self.end_headers()
        if authorized: self.wfile.write(json.dumps({'choices':[{'message':{'content':'Готово'}}]}).encode())
    def log_message(self, *_): pass
HTTPServer(('127.0.0.1', int(sys.argv[sys.argv.index('--port') + 1])), Handler).serve_forever()
''')
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    model = tmp_path / "model.gguf"
    model.touch()
    server = LlamaServer(script, model, tmp_path / "llm.log")
    with server:
        assert server.chat([{"role": "user", "content": "Привіт"}], 20) == "Готово"
        args = Path(str(model) + ".args").read_text()
        assert "--host 127.0.0.1" in args and "--no-webui" in args and "-np 1" in args
        assert server.model_used.endswith("GPU")
    assert server.process is None


def test_drop_repeats_removes_facts_restated_from_points_and_earlier_topics():
    from voice_to_speech.summary import _drop_repeats
    topics = [
        {"points": ["Supabase надає авторизацію та базу даних Postgres."],
         "facts": ["Supabase надає авторизацію та базу даних Postgres", "Вартість аккаунту — 25 доларів"]},
        {"points": ["Supabase надає авторизацію та базу даних Postgres!", "Worker створює кімнату."],
         "facts": ["Вартість аккаунту — 25 доларів", "Вартість аккаунту — 35 доларів"]},
    ]
    result = _drop_repeats(topics)
    assert result[0]["facts"] == ["Вартість аккаунту — 25 доларів"]
    assert result[1]["points"] == ["Worker створює кімнату."]
    assert result[1]["facts"] == ["Вартість аккаунту — 35 доларів"]
