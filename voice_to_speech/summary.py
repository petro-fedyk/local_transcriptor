"""Offline, resumable meeting summaries using a local llama.cpp server."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from difflib import SequenceMatcher
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import threading
import time
from urllib import error, request
import uuid

from .textfilter import _normalized
from . import guard

LOG = logging.getLogger(__name__)
SESSION_ID = re.compile(r"^(meeting|upload|summary)_[0-9_-]+$")
ALLOWED_FILES = {"transcript_hq.txt", "transcript.txt", "transcript_hq.srt", "summary_input.txt", "summary_input.srt", "summary_input.md"}
TIME = r"(\d{1,2}):(\d{2}):(\d{2})(?:[.,](\d{3}))?"
RANGE = re.compile(rf"^\[{TIME}\s*-\s*{TIME}\]\s*(.*)$")
SINGLE = re.compile(rf"^\[{TIME}\]\s*(.*)$")
LABEL = re.compile(r"^\[(Система|Мікрофон)\]\s*(.*)$")
LANGUAGE = re.compile(r"\s+\([a-zA-Z]{2}\)$")
SRT_TIME = re.compile(rf"^{TIME}\s*-->\s*{TIME}$")
THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
WORD = re.compile(r"\w+(?:['’]\w+)*", re.UNICODE)
CHUNK_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "title": {"type": "string"}, "summary": {"type": "string"},
        "points": {"type": "array", "items": {"type": "string"}, "maxItems": 10},
        "facts": {"type": "array", "items": {"type": "string"}, "maxItems": 15},
        "decisions": {"type": "array", "items": {"type": "string"}},
        "tasks": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                  "properties": {"who": {"type": "string"}, "what": {"type": "string"}, "due": {"type": "string"}},
                  "required": ["who", "what", "due"]}},
        "open_questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["title", "summary", "points", "facts", "decisions", "tasks", "open_questions"],
}
CHUNK_CHARS = 3000
CHUNK_REPLY_TOKENS = 2500
OVERVIEW_CHARS = 6000
NOTES_FORMAT = 4
OVERVIEW_SCHEMA = {"type": "object", "additionalProperties": False,
                   "properties": {"overview": {"type": "array", "items": {"type": "string"}}},
                   "required": ["overview"]}


@dataclass(frozen=True)
class Row:
    start: float | None
    end: float | None
    source: str | None
    text: str


def _seconds(groups):
    h, m, s, ms = groups
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms or 0) / 1000


def _content(value):
    match = LABEL.match(value.strip())
    if match:
        source = "system" if match[1] == "Система" else "mic"
        value = match[2]
    else:
        source = None
    return source, LANGUAGE.sub("", value.strip())


def parse_transcript(text: str, filename: str) -> list[Row]:
    """Parse live, HQ, SRT, or paragraph text without removing spoken words."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line for line in text.splitlines() if not line.strip().startswith("Транскрипція:"))
    if filename.lower().endswith(".srt"):
        rows = []
        for block in re.split(r"\n\s*\n", text.strip()):
            lines = block.splitlines()
            if len(lines) > 1 and lines[0].strip().isdigit() and SRT_TIME.match(lines[1].strip()):
                lines = lines[1:]
            match = SRT_TIME.match(lines[0].strip()) if lines else None
            if match:
                source, content = _content(" ".join(line.strip() for line in lines[1:] if line.strip()))
                if content:
                    rows.append(Row(_seconds(match.groups()[:4]), _seconds(match.groups()[4:]), source, content))
            elif block.strip():
                rows.append(Row(None, None, None, block.strip()))
        return rows
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if any(RANGE.match(line) or SINGLE.match(line) for line in lines):
        rows = []
        for line in lines:
            match = RANGE.match(line)
            if match:
                source, content = _content(match[9])
                rows.append(Row(_seconds(match.groups()[:4]), _seconds(match.groups()[4:8]), source, content))
                continue
            match = SINGLE.match(line)
            if match:
                source, content = _content(match[5])
                rows.append(Row(_seconds(match.groups()[:4]), None, source, content))
            else:
                rows.append(Row(None, None, None, line))
        return rows
    return [Row(None, None, None, paragraph.strip()) for paragraph in re.split(r"\n\s*\n", text.strip()) if paragraph.strip()]


def _tokens(value):
    return [(match.group(), _normalized(match.group()), match.start(), match.end()) for match in WORD.finditer(value)]


def _cut_tokens(value, indices):
    tokens = _tokens(value)
    if not indices:
        return value
    # Retain punctuation next to surviving words whenever possible.
    pieces = []
    for index, token in enumerate(tokens):
        if index in indices:
            continue
        start = token[2]
        end = tokens[index + 1][2] if index + 1 < len(tokens) else len(value)
        pieces.append(value[start:end])
    return " ".join(piece.strip() for piece in pieces).strip() if pieces else ""


def _close(a: Row, b: Row, window: float):
    return a.start is not None and b.start is not None and a.start <= (b.end if b.end is not None else b.start) + window and b.start <= (a.end if a.end is not None else a.start) + window


def _overlap(a: Row, b: Row, window: float):
    # Live transcript rows have start times only; their approximate overlap is
    # bounded by the same window used for full echo detection.
    if a.end is None or b.end is None:
        return _close(a, b, window)
    return a.start <= b.end and b.start <= a.end


def dedupe_rows(rows, window_s=8.0) -> list[Row]:
    ordered = sorted(rows, key=lambda row: (row.start is None, row.start if row.start is not None else 0))
    system = [row for row in ordered if row.source == "system" and row.start is not None]
    result = []
    previous = {}
    for row in ordered:
        if row.start is None or row.source is None:
            result.append(row)
            continue
        text = row.text
        if row.source == "mic":
            candidates = [other for other in system if _close(row, other, window_s)]
            normalized = _normalized(text)
            if normalized and any(SequenceMatcher(None, normalized, _normalized(other.text)).ratio() >= .7 for other in candidates):
                continue
            tokens = _tokens(text)
            words = [token[1] for token in tokens]
            remove = set()
            for other in candidates:
                if not _overlap(row, other, window_s):
                    continue
                other_words = [token[1] for token in _tokens(other.text)]
                for block in SequenceMatcher(None, words, other_words, autojunk=False).get_matching_blocks():
                    if block.size >= 4:
                        remove.update(range(block.a, block.a + block.size))
            text = _cut_tokens(text, remove)
            if remove and len(_tokens(text)) < 3:
                continue
        prior = previous.get(row.source)
        if prior is not None and prior.start is not None and row.start - (prior.end if prior.end is not None else prior.start) <= 3:
            previous_words = [token[1] for token in _tokens(prior.text)]
            current_words = [token[1] for token in _tokens(text)]
            count = min(len(previous_words), len(current_words))
            while count >= 4 and previous_words[-count:] != current_words[:count]:
                count -= 1
            if count >= 4:
                text = _cut_tokens(text, set(range(count)))
                if not text:
                    continue
        current = replace(row, text=text)
        result.append(current)
        previous[row.source] = current
    return result


def _stamp(seconds):
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:02}:{minutes:02}:{secs:02}"


def format_rows(rows) -> str:
    lines = []
    for row in rows:
        parts = []
        if row.start is not None:
            parts.append(f"[{_stamp(row.start)}]")
        if row.source:
            parts.append("[Система]" if row.source == "system" else "[Мікрофон]")
        parts.append(row.text)
        lines.append(" ".join(parts))
    return "\n".join(lines) + ("\n" if lines else "")


def chunk_rows(rows, max_chars=CHUNK_CHARS) -> list[list[Row]]:
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    chunks, current, length = [], [], 0
    for row in rows:
        pieces = [row]
        # Formatting includes metadata, its separators, and the final newline.
        prefix_size = len(format_rows([replace(row, text="")]))
        capacity = max_chars - prefix_size
        if capacity < 0 or (capacity == 0 and row.text):
            raise ValueError("max_chars is too small for row metadata and text")
        if len(row.text) > capacity:
            words = re.findall(r"\S+\s*", row.text)
            pieces, part = [], ""
            for word in words:
                if part and len(part) + len(word) > capacity:
                    pieces.append(replace(row, text=part.strip()))
                    part = ""
                if len(word) > capacity:
                    if part:
                        pieces.append(replace(row, text=part.strip()))
                        part = ""
                    pieces.extend(replace(row, text=word[i:i + capacity]) for i in range(0, len(word), capacity))
                else:
                    part += word
            if part:
                pieces.append(replace(row, text=part.strip()))
        for piece in pieces:
            size = len(format_rows([piece]))
            if current and length + size > max_chars:
                chunks.append(current)
                current, length = [], 0
            current.append(piece)
            length += size
    if current:
        chunks.append(current)
    return chunks


class LlmError(RuntimeError):
    pass


class LlamaServer:
    _no_webui = {}
    _fit_support = {}
    _devices = {}
    _probe_lock = threading.Lock()

    def __init__(self, server_path, model_path, log_path, ctx=8192, ngl=99):
        self.server_path, self.model_path, self.log_path = map(Path, (server_path, model_path, log_path))
        self.ctx, self.ngl = ctx, ngl
        self.process = None
        self._log = None
        self.port = None
        self.key = None
        self.model_used = None
        self.hint = None
        self._requested_ngl = ngl
        self._configured = False
        self._fit = False
        self._margin = None
        self._env = None
        self.threads = None  # -t/-tb; set by the summary queue (few threads when layers are on the GPU)
        self._aborted = False

    def _probe(self):
        """Probe each binary once, using exactly the launch environment."""
        with self._probe_lock:
            if self.server_path not in self._no_webui or self.server_path not in self._fit_support:
                try:
                    probe = subprocess.run([str(self.server_path), "--help"], capture_output=True,
                                           text=True, timeout=15, env=self._env)
                    help_text = probe.stdout + probe.stderr
                except (OSError, subprocess.TimeoutExpired):
                    help_text = ""
                self._no_webui[self.server_path] = "--no-webui" in help_text
                self._fit_support[self.server_path] = bool(re.search(r"(?<!\S)--fit(?:\s|[=,]|$)", help_text))
            if self.server_path not in self._devices:
                try:
                    probe = subprocess.run([str(self.server_path), "--list-devices"], capture_output=True,
                                           text=True, timeout=15, env=self._env)
                    output = probe.stdout + "\n" + probe.stderr
                    # Match device entries, never CUDA loader diagnostics or the CPU backend.
                    available = probe.returncode == 0 and bool(re.search(
                        r"^\s*(?:CUDA|GPU|Vulkan|Metal|SYCL|HIP|ROCm)\s*\d+\s*:",
                        output, re.MULTILINE | re.IGNORECASE))
                    reason = "" if available else (
                        "CUDA backend unavailable (libcudart missing?): "
                        + (output.strip()[-500:] or "no GPU devices listed"))
                except (OSError, subprocess.TimeoutExpired) as exc:
                    available = False
                    reason = f"CUDA backend unavailable: --list-devices failed ({exc})"
                self._devices[self.server_path] = (available, reason)
            return self._devices[self.server_path]

    def _device_label(self):
        if not self._fit and self.ngl == 0:
            return "CPU"
        # The offload line can precede a long context/buffer log; _tail() is too short.
        counts = None
        try:
            with self.log_path.open("rb") as handle:
                handle.seek(getattr(self, "_log_start", 0))
                for raw_line in handle:
                    match = re.search(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers?\s+to\s+GPU\b",
                                      raw_line.decode("utf-8", errors="replace"), re.IGNORECASE)
                    if match:
                        offloaded, total = map(int, match.groups())
                        if 0 <= offloaded <= total and total > 0:
                            counts = offloaded, total
        except OSError:
            pass
        if counts is not None:
            offloaded, total = counts
            return "CPU" if offloaded == 0 else "GPU" if offloaded == total else f"частково GPU ({offloaded}/{total})"
        return "GPU (fit)" if self._fit else "GPU (offload не підтверджено)"

    def _tail(self):
        try:
            with self.log_path.open("rb") as handle:
                handle.seek(getattr(self, "_log_start", 0))
                return handle.read()[-3000:].decode("utf-8", errors="replace")
        except OSError:
            return ""

    def _oom(self, exc):
        response = exc.read().decode("utf-8", errors="replace") if isinstance(exc, error.HTTPError) else ""
        value = (str(exc) + response + self._tail()).casefold()
        return any(mark in value for mark in ("out of memory", "cudamalloc", "failed to allocate", "erroroutofdevicememory"))

    def _start(self):
        if self._aborted:
            raise LlmError("Модель зупинено аварійно.")
        if self._env is None:
            self._env = os.environ.copy()
        if not self._configured:
            available, reason = self._probe()
            self._fit = (available and self._fit_support[self.server_path]
                         and self._requested_ngl > 0 and self._margin is not None)
            if not available:
                self.ngl = 0
                self.hint = "Модель підсумків працює на CPU. " + reason
                LOG.warning("%s", self.hint)
            elif self._margin is None and self._requested_ngl > 0:
                self.ngl = 0
                self.hint = "Не вдалося визначити обсяг VRAM для резерву 20% — модель підсумків працює на CPU."
                LOG.warning("%s", self.hint)
            elif self._fit:
                # Fit owns the layer count, ignoring the legacy estimate below.
                self.ngl = self._requested_ngl
            self._configured = True
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("ab")
        self._log_start = self._log.tell()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.key = secrets.token_hex(16)
        placement = ["-fit", "on", "-fitt", str(self._margin)] if self._fit else ["-ngl", str(self.ngl)]
        args = [str(self.server_path), "-m", str(self.model_path), "-c", str(self.ctx), *placement, "--host", "127.0.0.1", "--port", str(self.port), "--api-key", self.key, "-np", "1"]
        if self.threads:
            args += ["-t", str(self.threads), "-tb", str(self.threads)]
        if self._no_webui[self.server_path]:
            args.append("--no-webui")
        try:
            self.process = subprocess.Popen(args, stdout=self._log, stderr=subprocess.STDOUT,
                                            preexec_fn=lambda: os.nice(10), env=self._env)
        except OSError as exc:
            raise LlmError(f"Не вдалося запустити модель: {exc}") from exc
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            process = self.process
            if self._aborted or process is None:
                raise LlmError("Модель зупинено аварійно.")
            if process.poll() is not None:
                raise LlmError("Не вдалося запустити модель: " + self._tail())
            try:
                with request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as response:
                    if response.status == 200:
                        self.model_used = f"{self.model_path.stem} · {self._device_label()}"
                        return
            except (OSError, error.URLError):
                pass
            time.sleep(.2)
        raise LlmError("Час очікування моделі вичерпано: " + self._tail())

    def __enter__(self):
        self._aborted = False
        self._configured = False
        self._fit = False
        self.hint = None
        self.ngl = self._requested_ngl
        self._env = os.environ.copy()
        memory = guard.gpu_memory()
        self._margin = guard.required_free_vram_mb(memory["total_mb"]) if memory else None
        if memory is not None:
            free = memory["free_mb"]
            # Compatibility estimate only; a fit-capable binary chooses its own layers.
            safe_ngl = (99 if free >= self._margin + 3000 else
                        20 if free >= self._margin + 1200 else 0)
            self.ngl = min(self.ngl, safe_ngl)
        while True:
            try:
                self._start()
                return self
            except Exception as exc:
                oom = self._oom(exc)
                self.stop()
                if not oom or (not self._fit and self.ngl == 0):
                    raise
                self._reduce_offload()

    def _reduce_offload(self):
        self.ngl = 0 if self._fit or self.ngl <= 20 else 20
        self._fit = False
        if self.ngl == 0:
            self.hint = "Недостатньо відеопам’яті: модель підсумків працює на CPU."
            LOG.warning("%s", self.hint)

    def chat(self, messages, max_tokens, temperature=.3, schema=None):
        body = {"model": self.model_path.stem, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "meeting_summary", "schema": schema}}
        while True:
            payload = json.dumps(body).encode()
            req = request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
            try:
                with request.urlopen(req, timeout=900) as response:
                    return json.loads(response.read())["choices"][0]["message"]["content"]
            except error.HTTPError as exc:
                if self._aborted:
                    raise LlmError("Модель зупинено аварійно.") from exc
                if exc.code == 400 and schema is not None and body["response_format"]["type"] == "json_schema":
                    body["response_format"] = {"type": "json_object", "schema": schema}
                    continue
                if self.ngl == 0 or not self._oom(exc):
                    raise LlmError(f"Помилка відповіді моделі: {exc}") from exc
                self.stop()
                self._reduce_offload()
                self._start()
            except Exception as exc:
                if self._aborted:
                    raise LlmError("Модель зупинено аварійно.") from exc
                if self.ngl == 0 or not self._oom(exc):
                    raise LlmError(f"Помилка відповіді моделі: {exc}") from exc
                self.stop()
                self._reduce_offload()
                self._start()

    def abort(self):
        """Kill the server from another thread (emergency stop): frees its RAM/VRAM, no OOM retry or restart."""
        self._aborted = True
        self.stop()

    def stop(self):
        process = self.process
        self.process = None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if self._log is not None:
            self._log.close()
            self._log = None

    def __exit__(self, *_):
        self.stop()


def _answer(chat, prompt, max_tokens):
    answer = chat([{"role": "system", "content": "Відповідай українською Markdown. Не вигадуй фактів, осіб або строків. Якщо даних немає, напиши «Немає.»."}, {"role": "user", "content": prompt}], max_tokens)
    return THINK.sub("", answer).strip()


def _clean_summary(text: str) -> str:
    """Normalize the final Markdown and remove echoed formatting instructions."""
    headings = ("Коротко", "Теми", "Рішення", "Завдання", "Відкриті питання")
    sections = {heading: [] for heading in headings}
    current = None
    instruction = re.compile(r"\s*\([^)]*(?:маркер|реченн|формат|для кожної теми)[^)]*\)", re.IGNORECASE)
    template_label = re.compile(
        r"^(?:\*\*\s*(?:Назва|Опис)(?:\s*\([^)]*\))?\s*:?\s*\*\*\s*:?\s*|"
        r"(?:Назва|Опис)(?:\s*\([^)]*\))?\s*:\s*)",
        re.IGNORECASE,
    )
    for raw_line in text.splitlines():
        line = instruction.sub("", raw_line).rstrip()
        match = re.fullmatch(r"##\s+(.+?)\s*", line)
        if match:
            if match[1] in sections:
                current = match[1]
            else:
                sections[current or "Коротко"].append("### " + match[1])
            continue
        if line.strip() == "# Підсумок зустрічі":
            continue
        if line.startswith("# "):
            line = line[2:]
        if current and re.fullmatch(r"#{3,}\s*" + re.escape(current) + r"\s*[:.]?\s*", line, re.IGNORECASE):
            continue
        bullet = re.match(r"^(\s*(?:[-*+]\s+|\d+[.)]\s+))(.*)$", line)
        content = bullet[2] if bullet else line.lstrip()
        cleaned = template_label.sub("", content)
        if cleaned != content:
            line = cleaned if current == "Теми" else (bullet[1] if bullet else "") + cleaned
        sections[current or "Коротко"].append(line)

    brief = sections["Коротко"]
    if not any(re.match(r"^\s*[-*+]\s+", line) for line in brief):
        prose = " ".join(line.strip() for line in brief if line.strip() and line.strip() != "Немає.")
        if prose and not any(line.lstrip().startswith("### ") for line in brief):
            sections["Коротко"] = ["- " + sentence.strip() for sentence in re.split(r"(?<=[.!?…])\s+", prose) if sentence.strip()]
    parts = ["# Підсумок зустрічі"]
    for heading in headings:
        content = re.sub(r"\n{3,}", "\n\n", "\n".join(sections[heading]).strip()) or "Немає."
        parts.append(f"## {heading}\n{content}")
    return "\n\n".join(parts)


def _plain(value):
    """Keep model data on one line and prevent it from adding Markdown structure."""
    value = re.sub(r"<[^>]*>", " ", value)
    value = re.sub(r"[`*_#~|>\[\]]", "", value)
    value = re.sub(r"(?:^|\s)[-+]\s+", " ", value)
    return " ".join(value.split()).strip()


def _json_reply(chat, prompt, schema, cancelled, valid, max_tokens=1200):
    messages = [
        {"role": "system", "content": "Відповідай лише JSON українською. Використовуй тільки факти з наданого тексту; не вигадуй осіб, строків чи рішень."},
        {"role": "user", "content": prompt},
    ]
    for temperature in (.3, .1):
        if cancelled():
            raise InterruptedError("Підсумок скасовано.")
        answer = chat(messages, max_tokens, temperature=temperature, schema=schema)
        cleaned = THINK.sub("", answer).strip()
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict) and valid(parsed):
                return parsed
        except (TypeError, ValueError):
            pass
    return None


def _strings(value):
    return [_plain(item) for item in value if isinstance(item, str) and _plain(item)] if isinstance(value, list) else []


def _note(value, strict=False):
    """Validate a chunk note; strict also requires the detailed fields a fresh model reply must carry."""
    if not isinstance(value, dict) or not isinstance(value.get("title"), str) or not isinstance(value.get("summary"), str):
        return None
    required = ("points", "facts", "decisions", "tasks", "open_questions") if strict else ("decisions", "tasks", "open_questions")
    if any(not isinstance(value.get(key), list) for key in required):
        return None
    if strict and any(not isinstance(item, str) for key in ("points", "facts") for item in value[key]):
        return None
    tasks = []
    for task in value["tasks"]:
        if not isinstance(task, dict) or any(not isinstance(task.get(key), str) for key in ("who", "what", "due")):
            return None
        clean = {key: _plain(task[key]) for key in ("who", "what", "due")}
        if clean["what"]:
            tasks.append(clean)
    title = " ".join(_plain(value["title"]).split()[:8])
    return {"title": title, "summary": _plain(value["summary"]),
            "points": _strings(value.get("points"))[:10],
            "facts": [fact for fact in _strings(value.get("facts")) if len(fact.split()) >= 2][:15],
            "decisions": _strings(value["decisions"]), "tasks": tasks,
            "open_questions": _strings(value["open_questions"])}


def _unique(values, key=lambda value: value):
    result, normalized = [], []
    for value in values:
        text = _normalized(key(value))
        if text and not any(SequenceMatcher(None, text, prior).ratio() >= .85 for prior in normalized):
            result.append(value)
            normalized.append(text)
    return result


def _exact_unique(values):
    # Facts differing only in a number or date must both survive, so no fuzzy matching here.
    result, seen = [], set()
    for value in values:
        text = " ".join(value.casefold().split()).rstrip(".;:!").rstrip()
        if text and text not in seen:
            result.append(value)
            seen.add(text)
    return result


def _topics(chunks, notes):
    topics = []
    for index, chunk in enumerate(chunks):
        note = notes[str(index)]
        start = next((row.start for row in chunk if row.start is not None), None)
        end = next((row.end if row.end is not None else row.start for row in reversed(chunk) if row.start is not None), None)
        topic = {**note, "start": start, "end": end}
        if topics and _normalized(topics[-1]["title"]) and SequenceMatcher(
                None, _normalized(topics[-1]["title"]), _normalized(topic["title"])).ratio() >= .8:
            previous = topics[-1]
            previous["summary"] = " ".join(_unique([previous["summary"], topic["summary"]]))
            previous["end"] = topic["end"] if topic["end"] is not None else previous["end"]
            for key in ("points", "decisions", "open_questions"):
                previous[key] = _unique(previous[key] + topic[key])
            previous["facts"] = _exact_unique(previous["facts"] + topic["facts"])
            previous["tasks"] = _unique(previous["tasks"] + topic["tasks"],
                                        lambda task: " ".join(task[key] for key in ("who", "what", "due")))
        else:
            topics.append(topic)
    return topics


def _drop_repeats(topics):
    """Keep each point or fact once per summary: models re-state the same fact in points,
    facts and in later topics, which reads as "repeat after repeat"."""
    seen_points, seen_facts = [], set()
    for topic in topics:
        points = [item for item in topic["points"] if not any(
            SequenceMatcher(None, _normalized(item), prior).ratio() >= .85 for prior in seen_points)]
        normalized_points = [_normalized(item) for item in points]
        facts = []
        for item in topic["facts"]:
            text = _normalized(item)
            exact = " ".join(item.casefold().split()).rstrip(".;:!").rstrip()
            if not text or exact in seen_facts:
                continue
            # A fact already stated as a point (contained or near-identical) adds nothing.
            if any(text in point or SequenceMatcher(None, text, point).ratio() >= .85
                   for point in normalized_points):
                continue
            facts.append(item)
            seen_facts.add(exact)
        topic["points"], topic["facts"] = points, facts
        seen_points.extend(normalized_points)
    return topics


def _render_summary(topics, overview):
    decisions = _unique([item for topic in topics for item in topic["decisions"]])
    tasks = _unique([item for topic in topics for item in topic["tasks"]],
                    lambda task: " ".join(task[key] for key in ("who", "what", "due")))
    questions = _unique([item for topic in topics for item in topic["open_questions"]])
    blocks = ["# Підсумок зустрічі", "## Коротко\n" + ("\n".join("- " + item for item in overview) or "Немає.")]
    topic_blocks = []
    previous_end = 0
    for topic in topics:
        title = topic["title"] or "Частина"
        start, end = topic["start"], topic["end"]
        if start is not None:
            start = max(start, previous_end)
            end = max(end if end is not None else start, start)
            previous_end = end
            title += f" ({_stamp(start)[:5]}–{_stamp(end)[:5]})"
        block = "### " + title + "\n" + (topic["summary"] or "Немає.")
        if topic["points"]:
            block += "\n\n" + "\n".join("- " + item for item in topic["points"])
        if topic["facts"]:
            block += "\n\n**Факти й цифри:**\n" + "\n".join("- " + item for item in topic["facts"])
        topic_blocks.append(block)
    blocks.append("## Теми\n" + ("\n\n".join(topic_blocks) or "Немає."))
    blocks.append("## Рішення\n" + ("\n".join("- " + item for item in decisions) or "Немає."))
    task_lines = ["- [ ] " + " — ".join(part for part in (task["who"], task["what"], task["due"]) if part) for task in tasks]
    blocks.append("## Завдання\n" + ("\n".join(task_lines) or "Немає."))
    blocks.append("## Відкриті питання\n" + ("\n".join("- " + item for item in questions) or "Немає."))
    return "\n\n".join(blocks)


def _overview_input(topics, budget):
    """Reserve titles and newlines before sharing the remaining space for descriptions."""
    if not topics or budget < 1:
        return ""
    # If even one character per title cannot fit, sample across the whole meeting.
    count = min(len(topics), (budget + 1) // 2)
    if count < len(topics):
        topics = ([topics[-1]] if count == 1 else
                  [topics[i * (len(topics) - 1) // (count - 1)] for i in range(count)])
    titles = [topic["title"] for topic in topics]
    available = budget - (count - 1)
    title_chars = sum(map(len, titles))
    if title_chars > available:
        # Full titles cannot all fit; retain a prefix of every selected title.
        share, extra = divmod(available, count)
        return "\n".join(title[:share + (index < extra)] for index, title in enumerate(titles))
    remaining = available - title_chars
    lines = []
    for index, (title, topic) in enumerate(zip(titles, topics)):
        allowance = min(max(0, 240 - len(title)), remaining // (count - index))
        suffix = (": " + topic["summary"])[:allowance] if allowance > 2 and topic["summary"] else ""
        lines.append(title + suffix)
        remaining -= len(suffix)
    return "\n".join(lines)


def summarize(rows, chat, on_progress, cancelled, state) -> str:
    chunks = chunk_rows(rows)
    if state.get("format") != NOTES_FORMAT or not isinstance(state.get("notes"), dict):
        state["notes"] = {}
    state["format"] = NOTES_FORMAT
    notes = state["notes"]
    for index, chunk in enumerate(chunks):
        if cancelled():
            raise InterruptedError("Підсумок скасовано.")
        cached = _note(notes.get(str(index)))
        if cached is None:
            prompt = (f"Склади детальні нотатки до частини {index + 1} із {len(chunks)}, щоб читач без запису "
                      "міг відтворити, про що і як говорили. "
                      "title: до 8 слів; summary: 2–4 речення — про що йшлося і чим закінчилося; "
                      "points: 4–10 пунктів у порядку розмови — що пропонували, які аргументи, приклади, "
                      "заперечення та до чого дійшли; кожен пункт — повне речення з конкретикою, без загальників; "
                      "facts: до 15 найважливіших фактів про згадані числа, суми, дати, імена, назви, терміни й посилання, "
                      "яких ще немає в points; не переказуй points удруге; "
                      "кожен факт — коротка самодостатня фраза «що — значення», "
                      "наприклад: «Вартість виробництва у Львові — 5 тис. грн». "
                      "Голе число або окреме ім'я чи назва без контексту не є фактом. "
                      "decisions, tasks, open_questions: лише явно згадане. "
                      "Якщо чогось немає, поверни порожній список. "
                      "Для невідомого відповідального або строку поверни порожній рядок. Не додавай часові позначки. "
                      "Позначки [Мікрофон] і [Система] — це джерело звуку, а не імена людей; "
                      "не вигадуй розшифровок назв і абревіатур, яких немає в тексті.\n\n"
                      + format_rows(chunk))
            parsed = _json_reply(chat, prompt, CHUNK_SCHEMA, cancelled,
                                 lambda value: _note(value, strict=True) is not None, CHUNK_REPLY_TOKENS)
            cached = _note(parsed, strict=True)
            if cached is None:
                raw = _plain(" ".join(row.text for row in chunk))[:300]
                cached = {"title": f"Частина {index + 1}", "summary": raw, "points": [], "facts": [],
                          "decisions": [], "tasks": [], "open_questions": []}
            notes[str(index)] = cached
        else:
            notes[str(index)] = cached
        on_progress(index + 1, len(chunks), state)
    topics = _drop_repeats(_topics(chunks, notes))
    if cancelled():
        raise InterruptedError("Підсумок скасовано.")
    overview_prompt = "Склади 3–6 коротких пунктів огляду лише з цих тем і описів.\n\n"
    overview_input = _overview_input(topics, OVERVIEW_CHARS - len(overview_prompt))
    parsed = _json_reply(chat, overview_prompt + overview_input,
                         OVERVIEW_SCHEMA, cancelled,
                         lambda value: isinstance(value.get("overview"), list)) if topics else None
    overview = _strings(parsed.get("overview"))[:6] if parsed else []
    if not overview:
        overview = _unique([topic["summary"] for topic in topics if topic["summary"]])[:6]
    return _render_summary(topics, overview)


def _atomic_text(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{threading.get_native_id()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


class SummaryManager:
    def __init__(self, recordings, config, broadcast, gpu_busy, gpu_release, server_factory=LlamaServer,
                 governor=None, settings_store=None):
        self.recordings = Path(recordings)
        self._gov = governor
        self.settings_store = settings_store
        self.config = config
        self.broadcast = broadcast
        self.gpu_busy = gpu_busy
        self.gpu_release = gpu_release
        self.server_factory = server_factory
        self._llm_hint = None
        self._condition = threading.Condition(threading.RLock())
        self._jobs = {}
        self._pending = []
        self._closed = False
        self._load()
        self._worker = threading.Thread(target=self._work, name="vts-summary", daemon=True)
        self._worker.start()

    @staticmethod
    def _public(job):
        return {key: value for key, value in job.items() if not key.startswith("_")}

    def _save(self, job):
        path = self.recordings / job["session_id"] / "meta.json"
        try:
            meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            meta["summary_job"] = self._public(job)
            _atomic_text(path, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        except (OSError, ValueError):
            LOG.exception("Не вдалося зберегти стан підсумку")

    def _notify(self, job, force=False):
        moment = time.monotonic()
        if not force and moment - job.get("_last_event", 0) < 1:
            return
        job["_last_event"] = moment
        self._save(job)
        try:
            self.broadcast({"type": "job", "job": self._public(job)})
        except Exception:
            LOG.exception("Не вдалося надіслати стан підсумку")

    def _load(self):
        if not self.recordings.is_dir():
            return
        for folder in self.recordings.iterdir():
            if not folder.is_dir() or not SESSION_ID.fullmatch(folder.name):
                continue
            try:
                job = json.loads((folder / "meta.json").read_text(encoding="utf-8")).get("summary_job")
            except (OSError, ValueError):
                continue
            if not isinstance(job, dict) or job.get("kind") != "summary" or not job.get("id"):
                continue
            if job.get("status") in ("queued", "running"):
                job["status"] = "error"
                job["error"] = "Сервер було перезапущено — натисніть Продовжити."
                job["finished_at"] = datetime.now().astimezone().isoformat()
                self._save(job)
            job["_cancel"] = threading.Event()
            job["_last_event"] = 0
            self._jobs[job["id"]] = job

    def enqueue(self, session_id, file) -> dict:
        if not SESSION_ID.fullmatch(session_id) or file not in ALLOWED_FILES or (not session_id.startswith("summary_") and file.startswith("summary_input.")):
            raise ValueError("Некоректний файл підсумку.")
        folder = self.recordings / session_id
        if not folder.is_dir() or not (folder / file).is_file():
            raise FileNotFoundError("Файл транскрипції не знайдено.")
        with self._condition:
            if self._closed:
                raise RuntimeError("Чергу підсумків зупинено.")
            for existing in self._jobs.values():
                if existing["session_id"] == session_id and existing["status"] in ("queued", "running"):
                    return self._public(existing)
            job = {"id": uuid.uuid4().hex, "kind": "summary", "session_id": session_id, "name": f"Підсумок · {file}", "file": file,
                   "status": "queued", "progress": 0.0, "eta_s": None, "stage": "У черзі", "error": None,
                   "model_used": None, "result_url": None, "created_at": datetime.now().astimezone().isoformat(),
                   "started_at": None, "finished_at": None, "_cancel": threading.Event(), "_last_event": 0}
            if self._gov is not None:
                job["_ticket"] = self._gov.slot.ticket(job["name"], "llm")
            self._jobs[job["id"]] = job
            self._pending.append(job["id"])
            self._notify(job, True)
            self._condition.notify_all()
            return self._public(job)

    def list(self):
        with self._condition:
            return [self._public(job) for job in self._jobs.values()]

    def get(self, job_id):
        with self._condition:
            job = self._jobs.get(job_id)
            return self._public(job) if job else None

    def owns(self, job_id):
        with self._condition:
            return job_id in self._jobs

    def counts(self):
        with self._condition:
            return {key: sum(job["status"] == key for job in self._jobs.values()) for key in ("queued", "running")}

    def busy(self):
        return any(self.counts().values())

    def status(self):
        server_found = self.config.llm_server_path.is_file()
        model_found = self.config.llm_model_path.is_file()
        if not server_found:
            hint = "Виконайте vts models, щоб установити локальний сервер підсумків."
        elif not model_found:
            hint = "Виконайте vts models удома, щоб завантажити модель підсумків."
        else:
            hint = self._llm_hint or "Модель підсумків готова."
        return {"server_found": server_found, "model_found": model_found, "model": self.config.llm_model_path.name, "ready": server_found and model_found, "hint": hint}

    def cancel(self, job_id):
        with self._condition:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job["status"] in ("queued", "running"):
                job["_cancel"].set()
                if job["status"] == "queued":
                    job["status"] = "cancelled"
                    job["finished_at"] = datetime.now().astimezone().isoformat()
                    self._forget(job)
                self._notify(job, True)
                self._condition.notify_all()
            return self._public(job)

    def resume(self, job_id):
        with self._condition:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job["status"] not in ("cancelled", "error"):
                raise ValueError("Цю задачу не можна продовжити.")
            return self.enqueue(job["session_id"], job["file"])

    def shutdown(self, timeout=25):
        with self._condition:
            self._closed = True
            for job in self._jobs.values():
                if job["status"] in ("queued", "running"):
                    job["_cancel"].set()
                    if job["status"] == "queued":
                        job["status"] = "cancelled"
                        job["finished_at"] = datetime.now().astimezone().isoformat()
                        self._forget(job)
                        self._notify(job, True)
            self._condition.notify_all()
        if self._worker is not threading.current_thread():
            self._worker.join(timeout)

    def _wait_gpu(self, job, server=None):
        reason = self.gpu_busy()
        settings = job.get("_settings_at_admission")
        if settings is None and self.settings_store is not None:
            settings = self.settings_store.snapshot()
        parallel_live = bool(getattr(settings, "summary_during_live", False))
        while reason:
            if parallel_live and reason == "Очікує завершення запису":
                break
            if server is not None:
                server.stop()
                server = None
            job["stage"] = reason
            self._notify(job, True)
            if job["_cancel"].wait(2):
                raise InterruptedError("Підсумок скасовано.")
            reason = self.gpu_busy()
        live_wait = reason == "Очікує завершення запису"
        if not (parallel_live and live_wait):
            self.gpu_release()
        return server

    def _process(self, job):
        if self.settings_store is not None and job.get("_settings_at_admission") is None:
            job["_settings_at_admission"] = self.settings_store.snapshot()
        folder = self.recordings / job["session_id"]
        source = (folder / job["file"]).read_text(encoding="utf-8", errors="replace")
        rows = dedupe_rows(parse_transcript(source, job["file"]))
        formatted = format_rows(rows)
        _atomic_text(folder / "summary_source.txt", formatted)
        chunks = chunk_rows(rows)
        source_hash = hashlib.sha256(formatted.encode()).hexdigest()
        partial = folder / "summary.partial.json"
        try:
            state = json.loads(partial.read_text(encoding="utf-8"))
            if state.get("source_hash") != source_hash or state.get("chunk_count") != len(chunks) or state.get("format") != NOTES_FORMAT:
                state = {}
        except (OSError, ValueError):
            state = {}
        state.update(source_hash=source_hash, chunk_count=len(chunks), format=NOTES_FORMAT)
        state.setdefault("notes", {})
        _atomic_text(partial, json.dumps(state, ensure_ascii=False))
        if job["_cancel"].is_set():
            raise InterruptedError("Підсумок скасовано.")
        readiness = self.status()
        if not readiness["ready"]:
            raise LlmError(readiness["hint"])
        self._wait_gpu(job)
        job["stage"] = "Запуск моделі"
        self._notify(job, True)
        server = self.server_factory(self.config.llm_server_path, self.config.llm_model_path, self.config.llm_dir / "llama-server.log")
        if self._gov is not None:
            if hasattr(server, "threads"):
                requested_threads = getattr(job.get("_settings_at_admission"), "llm_threads", 0)
                server.threads = requested_threads or self._gov.suggested_threads()
            if self._gov.planned_device() == "CPU":
                server.ngl = server._requested_ngl = 0
        with server:
            self._governed(server)
            job["model_used"] = server.model_used
            self._llm_hint = getattr(server, "hint", None)
            self._notify(job, True)

            def chat(messages, max_tokens, temperature=.3, schema=None):
                nonlocal server
                if job["_cancel"].is_set():
                    raise InterruptedError("Підсумок скасовано.")
                prompt = messages[-1]["content"]
                if prompt.startswith("Склади 3–6"):
                    job["stage"] = "Зведення"
                    job["progress"] = max(job["progress"], .9)
                    self._notify(job, True)
                if self.gpu_busy():
                    self._wait_gpu(job, server)
                    server.__enter__()
                    self._governed(server)
                    job["model_used"] = server.model_used
                    self._llm_hint = getattr(server, "hint", None)
                if self._gov is not None:
                    self._gov.checkpoint(job["_cancel"])
                try:
                    result = server.chat(messages, max_tokens, temperature=temperature, schema=schema)
                except TypeError as exc:
                    if "unexpected keyword argument" not in str(exc):
                        raise
                    # Keep older injected server factories usable by callers.
                    result = server.chat(messages, max_tokens)
                job["model_used"] = server.model_used
                self._llm_hint = getattr(server, "hint", None)
                return result

            def progress(done, total, state):
                _atomic_text(partial, json.dumps(state, ensure_ascii=False))
                job["progress"] = .85 * done / max(total, 1)
                job["eta_s"] = (time.monotonic() - job["_started_mono"]) * (1 - job["progress"]) / job["progress"] if job["progress"] else None
                job["stage"] = f"Частина {done} з {total}"
                self._notify(job)

            result = summarize(rows, chat, progress, job["_cancel"].is_set, state)
            job["stage"] = "Зведення"
            job["progress"] = .95
            self._notify(job, True)
        if job["_cancel"].is_set():
            raise InterruptedError("Підсумок скасовано.")
        _atomic_text(folder / "summary.md", result + "\n")
        partial.unlink(missing_ok=True)
        job["result_url"] = f"/recordings/{job['session_id']}/summary.md"

    def _work(self):
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 15)
        except (OSError, AttributeError):
            pass
        while True:
            with self._condition:
                while not self._pending and not self._closed:
                    self._condition.wait()
                if self._closed and not self._pending:
                    return
                job = self._jobs[self._pending.pop(0)]
                if job["status"] == "cancelled":
                    self._forget(job)
                    continue
            def admit_summary():
                if self.settings_store is not None:
                    job["_settings_at_admission"] = self.settings_store.snapshot()
                return self._gov.admission("llm", job["_ticket"], model_path=self.config.llm_model_path)

            if self._gov is not None and not self._gov.slot.acquire(
                    job["_ticket"], job["_cancel"], admit_summary,
                    lambda reason: self._stage(job, reason)):
                continue
            with self._condition:
                if job["status"] == "cancelled":
                    self._release_slot()
                    continue
                job["status"] = "running"
                job["started_at"] = datetime.now().astimezone().isoformat()
                job["_started_mono"] = time.monotonic()
                if self._gov is not None:
                    job["stage"] = "Підготовка"
                    self._gov.job_started(job["name"])
                self._notify(job, True)
            status, failure = "error", "Помилка підсумку: невідома помилка."
            try:
                self._process(job)
                status, failure = "done", None
            except InterruptedError:
                status, failure = "cancelled", None
            except Exception as exc:
                emergency = self._gov.emergency_stop() if self._gov is not None else None
                if emergency:
                    # The governor already logged it with the last resource sample.
                    status, failure = "error", emergency
                    job["stage"] = "Зупинено аварійно"
                else:
                    status, failure = "error", f"Помилка підсумку: {exc}"
                    LOG.exception("Помилка підсумку")
            finally:
                with self._condition:
                    job["status"] = "cancelled" if job["_cancel"].is_set() else status
                    if job["status"] == "done":
                        job["progress"], job["eta_s"], job["stage"] = 1.0, 0, "Готово"
                    elif job["status"] == "error":
                        job["error"] = failure
                    job["finished_at"] = datetime.now().astimezone().isoformat()
                    self._notify(job, True)
                if self._gov is not None:
                    self._release_slot(job.get("error") if job["status"] == "error" else None)

    def _forget(self, job):
        if self._gov is not None:
            self._gov.slot.forget(job.get("_ticket"))

    def _release_slot(self, error=None):
        self._gov.job_finished(error)
        self._gov.slot.release()

    def _stage(self, job, reason):
        with self._condition:
            job["stage"] = reason
            self._notify(job, True)

    def _governed(self, server):
        if self._gov is None:
            return
        on_gpu = bool(getattr(server, "_fit", False) or getattr(server, "ngl", 0))
        planned = self._gov.planned_device()
        self._gov.set_device(("HYBRID" if planned == "HYBRID" else "GPU") if on_gpu else "CPU")
        # The emergency stopper kills llama-server (frees RAM/VRAM); never anything else.
        self._gov.set_kill(getattr(server, "abort", None) or server.stop)
