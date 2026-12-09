"""FastAPI application, lifecycle, local API, and WebSocket events."""

from __future__ import annotations

import asyncio
import codecs
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime
from functools import partial
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import QueryParams
from starlette.responses import Response
from starlette.types import Scope

from . import __version__
from .config import Config, Settings, SettingsError, SettingsStore
from .security import LocalOnlyMiddleware

LOG = logging.getLogger(__name__)
SESSION_RE = re.compile(r"^(meeting|upload|summary)_[0-9_-]+$")
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".mp4", ".ogg", ".oga", ".opus", ".flac", ".webm", ".aac", ".wma", ".mkv", ".mov"}
MAX_UPLOAD = 2 * 1024 * 1024 * 1024
MAX_SUMMARY_UPLOAD = 20 * 1024 * 1024
SUMMARY_FILES = {"transcript_hq.txt", "transcript.txt", "transcript_hq.srt", "summary_input.txt", "summary_input.srt", "summary_input.md"}
FILE_LABELS = {"transcript.txt": "Транскрипція", "transcript.srt": "Субтитри", "transcript_hq.txt": "Якісна транскрипція", "transcript_hq.partial.txt": "Часткова якісна транскрипція", "transcript_hq.srt": "Якісні субтитри", "system.wav": "Системний звук", "microphone.wav": "Мікрофон", "summary.md": "Підсумок зустрічі", "summary_source.txt": "Текст без дублів", "summary_input.txt": "Вхідний текст", "summary_input.srt": "Вхідний текст", "summary_input.md": "Вхідний текст"}
_DOWNLOAD_NAMES = {
    "transcript.txt": "transcript.txt",
    "transcript.srt": "subtitles.srt",
    "transcript_hq.txt": "transcript_hq.txt",
    "transcript_hq.srt": "subtitles_hq.srt",
    "transcript_hq.partial.txt": "transcript_hq_partial.txt",
    "summary.md": "summary.md",
    "summary_source.txt": "summary_source.txt",
    "system.wav": "system.wav",
    "microphone.wav": "microphone.wav",
}
_CYRILLIC = dict(zip(
    "абвгґдежзиіїйклмнопрстуфхцчшщьюяєыэъё",
    ("a", "b", "v", "h", "g", "d", "e", "zh", "z", "y", "i", "i", "i",
     "k", "l", "m", "n", "o", "p", "r", "s", "t", "u", "f", "kh", "ts",
     "ch", "sh", "shch", "", "iu", "ia", "ie", "y", "e", "", "io"),
    strict=True,
))
_INITIAL_CYRILLIC = {"є": "ye", "ї": "yi", "й": "y", "ю": "yu", "я": "ya", "ё": "yo"}
_SESSION_DATE = re.compile(r"^(meeting|upload|summary)_(\d{4}-\d{2}-\d{2})(?:_(\d{2}-\d{2}))?", re.ASCII)


def _sanitize_download_stem(stem: str) -> str:
    parts = []
    at_word_start = True
    previous = ""
    for char in stem:
        lower = char.lower()
        if lower in _CYRILLIC:
            latin = _CYRILLIC[lower]
            if at_word_start:
                latin = _INITIAL_CYRILLIC.get(lower, latin)
            elif previous == "з" and lower == "г":
                latin = "gh"
            parts.append(latin.capitalize() if char.isupper() else latin)
        elif char not in "'’ʼ":
            parts.append(char)
        if char not in "'’ʼ":
            at_word_start = not char.isalnum()
            previous = lower
    return re.sub(r"[^A-Za-z0-9-]+", "_", "".join(parts)).strip("_-")[:60].rstrip("_-")


def download_name(session_id: str, meta: object, filename: str) -> str:
    """Return a friendly name for a recognized recording artifact."""
    kind = _DOWNLOAD_NAMES.get(filename)
    if kind is None:
        match = re.fullmatch(r"(original|summary_input)\.([A-Za-z0-9]+)", filename)
        if not match:
            return filename
        prefix, extension = match.groups()
        kind = f"{'input' if prefix == 'summary_input' else prefix}.{extension}"

    stamp = _SESSION_DATE.match(session_id)
    fallback = stamp[2] if stamp else _sanitize_download_stem(session_id) or "recording"
    stem = ""
    if session_id.startswith("meeting_") and stamp and stamp[3]:
        stem = f"meeting_{stamp[2]}_{stamp[3]}"
    elif session_id.startswith(("upload_", "summary_")) and isinstance(meta, dict):
        original = meta.get("original_filename")
        if isinstance(original, str):
            stem = _sanitize_download_stem(Path(original).stem)
    return f"{stem or fallback}_{kind}"


def _read_recording_meta(folder: Path) -> dict:
    path = folder / "meta.json"
    try:
        if folder.is_symlink() or path.is_symlink() or not path.is_file():
            return {}
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


class RecordingFiles(StaticFiles):
    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        if isinstance(response, FileResponse) and QueryParams(scope["query_string"]).get("download") == "1":
            parts = Path(path).parts
            name = Path(path).name
            if len(parts) == 2 and SESSION_RE.fullmatch(parts[0]):
                session_id, filename = parts
                meta = await run_in_threadpool(_read_recording_meta, Path(self.directory) / session_id)
                name = download_name(session_id, meta, filename)
            ascii_name = re.sub(r'[^\x20-\x7e]|["\\]', "_", name)
            response.headers["Content-Disposition"] = (
                f'attachment; filename="{ascii_name}"; filename*=UTF-8\'\'{quote(name, safe="")}'
            )
        return response


def socket_activation_fd(env: dict[str, str], pid: int) -> int | None:
    """Return the inherited socket fd only for this process."""
    try:
        if int(env.get("LISTEN_PID", "0")) == pid and int(env.get("LISTEN_FDS", "0")) >= 1:
            return 3
    except ValueError:
        pass
    return None


_POWER_CACHE_SECONDS = 10.0
_POWER_CACHE_LIMIT = 16
_POWER_STATUS_LOCK = threading.Lock()
_POWER_STATUS_CACHE: dict[tuple, tuple[float, dict]] = {}
_POWER_PROFILES = {"power-saver", "balanced", "performance"}


def _read_power_attribute(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return None


_GDBUS_PROFILE = ["gdbus", "call", "--system", "--dest", "net.hadess.PowerProfiles",
                  "--object-path", "/net/hadess/PowerProfiles",
                  "--method", "org.freedesktop.DBus.Properties.Get", "net.hadess.PowerProfiles", "ActiveProfile"]


def _read_power_profile(profile_path: Path, runner) -> str | None:
    # gdbus is a small C client; powerprofilesctl starts a Python interpreter, so it is only the fallback.
    for command in (_GDBUS_PROFILE, ["powerprofilesctl", "get"]):
        try:
            result = runner(command, capture_output=True, text=True, timeout=1)
            profile = result.stdout.strip()
            if command is _GDBUS_PROFILE:
                match = re.search(r"'([a-z-]+)'", profile)
                profile = match[1] if match else ""
            if result.returncode == 0 and profile in _POWER_PROFILES:
                return profile
        except (OSError, subprocess.SubprocessError, UnicodeError):
            pass

    profile = _read_power_attribute(profile_path)
    if profile in {"low-power", "quiet"}:
        return "power-saver"
    return profile if profile in _POWER_PROFILES else None


def power_status(
    root: Path = Path("/sys/class/power_supply"),
    *,
    profile_path: Path = Path("/sys/firmware/acpi/platform_profile"),
    runner=None,
    clock=None,
) -> dict:
    runner = subprocess.run if runner is None else runner
    clock = time.monotonic if clock is None else clock
    key = (root, profile_path, runner, clock)
    with _POWER_STATUS_LOCK:
        now = clock()
        cached = _POWER_STATUS_CACHE.get(key)
        if cached is not None and 0 <= now - cached[0] < _POWER_CACHE_SECONDS:
            return cached[1].copy()

        on_ac = None
        battery_percent = None
        discharging = False
        try:
            supplies = sorted(root.iterdir())
        except OSError:
            supplies = []

        for item in supplies:
            kind = _read_power_attribute(item / "type")
            if kind == "Mains":
                online = _read_power_attribute(item / "online")
                if online in {"0", "1"}:
                    on_ac = online == "1" or on_ac is True
            elif kind == "Battery":
                if _read_power_attribute(item / "status") == "Discharging":
                    discharging = True
                if battery_percent is None:
                    try:
                        capacity = int(_read_power_attribute(item / "capacity") or "")
                    except ValueError:
                        continue
                    if 0 <= capacity <= 100:
                        battery_percent = capacity

        profile = _read_power_profile(profile_path, runner)
        status = {
            "on_ac": on_ac,
            "battery_percent": battery_percent,
            "profile": profile,
            "discharging": discharging,
            "low_power": profile == "power-saver" or discharging,
        }
        if key not in _POWER_STATUS_CACHE and len(_POWER_STATUS_CACHE) >= _POWER_CACHE_LIMIT:
            del _POWER_STATUS_CACHE[next(iter(_POWER_STATUS_CACHE))]
        _POWER_STATUS_CACHE[key] = (clock(), status)
        return status.copy()

def safe_session_path(recordings: Path, session_id: str) -> Path:
    if not SESSION_RE.fullmatch(session_id):
        raise HTTPException(400, "Некоректний ідентифікатор сесії.")
    root = recordings.resolve()
    candidate = root / session_id
    if candidate.is_symlink():
        raise HTTPException(400, "Некоректний шлях сесії.")
    path = candidate.resolve()
    if path.parent != root:
        raise HTTPException(400, "Некоректний шлях сесії.")
    return path


def create_app(config: Config | None = None, engine=None, capture_factory=None, segmenter_factory=None, *, open_browser: bool = False, summary_server_factory=None, sleep_guard=None, governor=None) -> FastAPI:
    config = config or Config()
    config.recordings.mkdir(parents=True, exist_ok=True)
    settings = SettingsStore(config.settings_path)
    if engine is None:
        from .engine import ModelManager
        engine = ModelManager(config.models)
    from .jobs import JobQueue
    from .live import LiveSession
    from .summary import LlamaServer, SummaryManager
    from .engine import trim_memory
    from .guard import SleepGuard, gpu_memory, DESKTOP_RESERVE_MB
    from .audio import CaptureSource, list_sources
    from .resources import Governor

    class State:
        pass

    state = State()
    state.loop = None
    state.clients: set[WebSocket] = set()
    state.clients_lock = threading.Lock()
    state.started = time.monotonic()
    state.idle_since = state.started
    state.last_busy = False
    state.idle_task = None
    state.uvicorn_server = None
    state.exiting = False
    state.open_browser = open_browser
    state.executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="vts-api")
    state.settings = settings
    state.engine = engine
    state.config = config
    state.sleep_guard = sleep_guard if sleep_guard is not None else SleepGuard()
    state.processing = {"enabled": False, "auto": True}
    state.preload_pending = False
    state.llama_server = None
    processing_lock = threading.RLock()
    model_lock = threading.RLock()
    settings_update_lock = asyncio.Lock()

    async def offload(fn, *args, **kwargs):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(state.executor, partial(fn, *args, **kwargs))

    async def send_event(event: dict):
        with state.clients_lock:
            clients = list(state.clients)
        stale = []
        for client in clients:
            try:
                await client.send_json(event)
            except Exception:
                stale.append(client)
        if stale:
            with state.clients_lock:
                state.clients.difference_update(stale)

    def broadcast(event: dict):
        loop = state.loop
        if loop is None or not loop.is_running():
            return
        kind = event.get("type")
        # Never build status() in the caller's thread: workers call this while holding
        # their own queue lock, and status() takes the other queues' locks, so two
        # workers notifying at once deadlocked the whole server. publish_status()
        # builds it off the event loop.
        if kind in ("status", "job", "backlog"):
            loop.call_soon_threadsafe(update_sleep_guard)
        if kind != "status":
            asyncio.run_coroutine_threadsafe(send_event(event), loop)
        if kind in ("status", "job", "backlog"):
            asyncio.run_coroutine_threadsafe(publish_status(), loop)

    def require_processing():
        if not state.processing["enabled"]:
            raise HTTPException(409, "Обробку вимкнено. Увімкніть обробку для транскрипції та підсумків.")

    def processing_call(fn, *args):
        # Serialize admission with disabling, including calls from auto-HQ's thread.
        with processing_lock:
            require_processing()
            return fn(*args)

    def auto_hq(session_id):
        with processing_lock:
            if state.processing["enabled"] and not state.exiting:
                return state.jobs.enqueue_session_hq(session_id)

    def live_snapshot():
        return state.live.snapshot() if hasattr(state, "live") else {"active": False, "finishing": False}

    # One background slot + a dynamic CPU/GPU ceiling shared by both queues (no resource gates).
    state.governor = governor if governor is not None else Governor(
        session_state=live_snapshot, log_path=config.data_dir / "logs" / "resources.log", settings_store=settings)
    if hasattr(state.governor, "settings_store"):
        state.governor.settings_store = settings
    state.jobs = JobQueue(config.recordings, settings, engine, broadcast=broadcast,
                          live_state=live_snapshot, governor=state.governor)
    state.live = LiveSession(config.recordings, settings, engine,
                             capture_factory=capture_factory or CaptureSource,
                             segmenter_factory=segmenter_factory,
                             broadcast=broadcast,
                             enqueue_hq=auto_hq)

    def gpu_busy() -> str | None:
        live = state.live.snapshot()
        # Record-only sessions use no GPU; the governor only throttles background CPU for them.
        if (live.get("active") or live.get("finishing")) and live.get("mode") != "record":
            return "Очікує завершення запису"
        # Queued transcriptions wait for the shared slot this summary holds; only a running one matters.
        if state.jobs.counts().get("running"):
            return "Очікує завершення транскрипції"
        return None

    def gpu_release():
        with model_lock, state.jobs._condition:
            if state.jobs.counts().get("running"):
                return False
            # The idle file queue keeps a separate reference to its last model.
            state.jobs._file_handle = None
            state.jobs._file_requested = None
            state.jobs._last_file_use = None
            states = getattr(engine, "states", None)
            unload = getattr(engine, "unload", None)
            if callable(states) and callable(unload):
                for name in tuple(states()):
                    unload(name)
            trim_memory()
            return True

    def tracked_summary_server(*args, **kwargs):
        # SummaryManager owns one worker and normally stops this on context exit.
        # Retain the last instance so disabling also releases any idle server.
        state.llama_server = (summary_server_factory or LlamaServer)(*args, **kwargs)
        return state.llama_server

    state.summary = SummaryManager(config.recordings, config, broadcast, gpu_busy, gpu_release,
                                   server_factory=tracked_summary_server, governor=state.governor,
                                   settings_store=settings)

    def busy() -> bool:
        session = state.live.snapshot()
        counts = state.jobs.counts()
        return bool(session.get("active") or session.get("finishing") or counts.get("queued") or counts.get("running") or state.summary.busy())

    def recording_only() -> bool:
        session = state.live.snapshot()
        return session.get("mode") == "record" and bool(session.get("active") or session.get("finishing"))

    def set_processing(enabled):
        with processing_lock:
            if not enabled and busy():
                raise HTTPException(409, "Є активний запис або задачі. Завершіть їх перед вимкненням обробки.")
            state.processing = {"enabled": enabled, "auto": False}
            if not enabled:
                state.preload_pending = False
                # Wait for an in-flight preload, then release its result too.
                with model_lock:
                    if state.llama_server is not None:
                        state.llama_server.stop()
                        state.llama_server = None
                    gpu_release()
            return dict(state.processing)

    def update_sleep_guard():
        state.sleep_guard.update(busy())

    def touch():
        state.idle_since = time.monotonic()

    def status() -> dict:
        update_sleep_guard()
        current = settings.snapshot()
        busy_now = busy()
        elapsed = time.monotonic() - state.idle_since
        idle_in = None if current.idle_shutdown_minutes == 0 or busy_now else max(0, round(current.idle_shutdown_minutes * 60 - elapsed))
        model_states = engine.states() if hasattr(engine, "states") else {}
        model_states = dict(model_states)
        model_states["cuda_hint"] = getattr(engine, "cuda_hint", None)
        return {"server": {"version": __version__, "port": config.port, "pid": os.getpid(),
                           "uptime_s": round(time.monotonic() - state.started), "idle_shutdown_in_s": idle_in},
                "models": model_states, "session": state.live.snapshot(), "jobs": state.jobs.counts(),
                "summary_jobs": state.summary.counts(),
                "power": power_status(), "processing": dict(state.processing),
                "sleep_guard": state.sleep_guard.state(), "resources": state.governor.snapshot()}

    async def publish_status():
        await send_event({"type": "status", **(await offload(status))})

    async def idle_loop():
        while not state.exiting:
            await asyncio.sleep(5)
            now_busy = busy()
            state.sleep_guard.update(now_busy)
            if state.last_busy and not now_busy:
                touch()
            state.last_busy = now_busy
            minutes = settings.snapshot().idle_shutdown_minutes
            if minutes and not now_busy and time.monotonic() - state.idle_since >= minutes * 60:
                state.exiting = True
                await send_event({"type": "shutdown", "reason": "idle"})
                if state.uvicorn_server is not None:
                    state.uvicorn_server.should_exit = True
                break
            if state.preload_pending:
                schedule_preload()

    def preload_live_model(explicit=False):
        with model_lock:
            current = settings.snapshot()
            if not state.processing["enabled"] or state.exiting:
                return
            if recording_only() and not explicit:
                state.preload_pending = True
                return
            try:
                engine.get(current.live_model)
            except Exception as exc:
                LOG.error("Не вдалося завантажити модель: %s", exc)
                broadcast({"type": "log", "level": "error", "text": str(exc)})
        broadcast({"type": "status"})

    def schedule_preload(explicit=False):
        enabled = state.processing["enabled"]
        state.preload_pending = enabled and recording_only() and not explicit
        if enabled and not state.preload_pending:
            threading.Thread(target=preload_live_model, args=(explicit,), name="vts-model-load", daemon=True).start()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state.loop = asyncio.get_running_loop()
        try:
            os.nice(10)
        except (OSError, AttributeError):
            pass
        power = await offload(power_status)
        state.processing = {"enabled": not power["low_power"], "auto": True}
        schedule_preload()
        state.idle_task = asyncio.create_task(idle_loop())
        if state.open_browser:
            import webbrowser
            state.loop.call_later(0.5, lambda: webbrowser.open(f"http://127.0.0.1:{config.port}/"))
        try:
            yield
        finally:
            state.exiting = True
            if state.idle_task:
                state.idle_task.cancel()
                try:
                    await state.idle_task
                except asyncio.CancelledError:
                    pass
            await offload(state.live.shutdown, 25)
            await offload(state.jobs.shutdown, 25)
            await offload(state.summary.shutdown, 25)
            state.governor.shutdown()
            state.sleep_guard.shutdown()
            state.executor.shutdown(wait=False, cancel_futures=True)
            state.loop = None

    app = FastAPI(lifespan=lifespan)
    app.state.vts = state
    app.add_middleware(LocalOnlyMiddleware, port=config.port)
    app.mount("/static", StaticFiles(directory=config.static_dir), name="static")
    app.mount("/recordings", RecordingFiles(directory=config.recordings), name="recordings")

    @app.get("/")
    async def index():
        return FileResponse(config.static_dir / "index.html")

    @app.get("/summary")
    async def summary_page():
        return FileResponse(config.static_dir / "summary.html")

    @app.get("/api/status")
    async def get_status():
        return await offload(status)

    @app.get("/api/guard/status")
    async def guard_status():
        def read_guard_status():
            update_sleep_guard()
            probe = state.processing["enabled"] and not recording_only()
            return {"sleep_guard": state.sleep_guard.state(), "gpu_memory": gpu_memory() if probe else None,
                    "desktop_reserve_mb": DESKTOP_RESERVE_MB}

        return await offload(read_guard_status)

    @app.post("/api/processing")
    async def update_processing(request: Request):
        try:
            data = await request.json()
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(422, "Вкажіть enabled: true або false.") from exc
        if not isinstance(data, dict) or set(data) != {"enabled"} or type(data["enabled"]) is not bool:
            raise HTTPException(422, "Вкажіть enabled: true або false.")
        async with settings_update_lock:
            value = await offload(set_processing, data["enabled"])
            if data["enabled"]:
                schedule_preload(explicit=True)
        touch()
        await publish_status()
        return value

    @app.get("/api/settings")
    async def get_settings():
        return {**asdict(settings.snapshot()), "_defaults": asdict(Settings()),
                "_max_cpu_count": os.cpu_count() or 1}

    @app.post("/api/settings")
    async def update_settings(request: Request):
        try:
            patch = await request.json()
            async with settings_update_lock:
                previous = settings.snapshot()
                value = await offload(settings.update, patch)
                if value.live_model != previous.live_model:
                    schedule_preload()
        except (SettingsError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        touch()
        if (value.system_source != previous.system_source or value.mic_source != previous.mic_source):
            current = state.live.snapshot()
            if current.get("active"):
                await offload(state.live.set_sources, current["sources"]["system"], current["sources"]["mic"])
        await publish_status()
        return asdict(value)

    @app.get("/api/sources")
    async def get_sources():
        return await offload(list_sources)

    @app.post("/api/session/start")
    async def start_session(request: Request):
        data = await request.json()
        system, mic = data.get("system", True), data.get("mic", False)
        if type(system) is not bool or type(mic) is not bool:
            raise HTTPException(422, "Джерела мають бути так або ні.")
        mode = data.get("mode", "live")
        if mode not in ("record", "live"):
            raise HTTPException(422, "Режим має бути record або live.")

        def start():
            with processing_lock:
                if mode == "live" and not state.processing["enabled"]:
                    raise HTTPException(409, "Обробку вимкнено. Увімкніть обробку або виберіть «Записати аудіо».")
                if state.live.snapshot().get("active"):
                    return (*state.live.start(system, mic, mode=mode), None)
                # Live transcription always runs when processing is enabled; background work is throttled.
                return (*state.live.start(system, mic, mode=mode), None)

        async with settings_update_lock:
            session_id, started, notice = await offload(start)
        if notice:
            broadcast({"type": "log", "level": "warning", "text": notice})
        touch()
        await publish_status()
        return {"session_id": session_id, "started": started, "notice": notice}

    @app.post("/api/session/stop")
    async def stop_session():
        session_id, stopped = await offload(state.live.stop)
        touch()
        if state.preload_pending:
            schedule_preload()
        await publish_status()
        return {"session_id": session_id, "stopped": stopped}

    @app.post("/api/session/sources")
    async def set_sources(request: Request):
        data = await request.json()
        system, mic = data.get("system"), data.get("mic")
        if type(system) is not bool or type(mic) is not bool:
            raise HTTPException(422, "Вкажіть обидва джерела як так або ні.")
        result = await offload(state.live.set_sources, system, mic)
        touch()
        await publish_status()
        return result if isinstance(result, dict) else state.live.snapshot()

    @app.get("/api/sessions")
    async def get_sessions():
        def listing():
            items = []
            for folder in sorted(config.recordings.iterdir(), key=lambda p: p.name.split("_", 1)[-1], reverse=True):
                if not folder.is_dir() or not SESSION_RE.fullmatch(folder.name) or folder.is_symlink():
                    continue
                meta = _read_recording_meta(folder)
                files = []
                for path in sorted(folder.iterdir()):
                    if not path.is_file() or path.is_symlink():
                        continue
                    if path.name not in FILE_LABELS and not path.name.startswith("original."):
                        continue
                    size = path.stat().st_size
                    if path.suffix == ".wav" and size <= 44:
                        continue
                    files.append({"name": path.name, "label": FILE_LABELS.get(path.name, "Початковий файл"),
                                  "url": f"/recordings/{quote(folder.name)}/{quote(path.name)}", "size": size,
                                  "download_name": download_name(folder.name, meta, path.name)})
                items.append({"id": folder.name, "kind": folder.name.split("_", 1)[0],
                              "meta": meta, "files": files})
            return items
        return {"sessions": await offload(listing)}

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str):
        path = safe_session_path(config.recordings, session_id)
        snap = state.live.snapshot()
        if snap.get("id") == session_id and (snap.get("active") or snap.get("finishing")):
            raise HTTPException(409, "Зупиніть сесію перед видаленням.")
        if any(j.get("session_id") == session_id and j.get("status") in ("queued", "running") for j in state.jobs.list() + state.summary.list()):
            raise HTTPException(409, "Дочекайтеся завершення задачі перед видаленням.")
        if not path.is_dir():
            raise HTTPException(404, "Сесію не знайдено.")
        await offload(shutil.rmtree, path)
        touch()
        await publish_status()
        return {"deleted": session_id}

    @app.post("/api/jobs/upload", status_code=202)
    async def upload(file: UploadFile):
        require_processing()
        filename = Path(file.filename or "").name
        extension = Path(filename).suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(422, "Непідтримуваний формат файлу.")
        session_id = f"upload_{datetime.now():%Y-%m-%d_%H-%M-%S_%f}"
        folder = config.recordings / session_id
        await offload(folder.mkdir, parents=True, exist_ok=False)
        destination = folder / f"original{extension}"
        total = 0
        queued = False
        try:
            out = await offload(destination.open, "wb")
            try:
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_UPLOAD:
                        raise HTTPException(413, "Файл перевищує ліміт 2 ГіБ.")
                    await offload(out.write, chunk)
            finally:
                await offload(out.close)
            meta = {"id": session_id, "kind": "upload", "original_filename": filename,
                    "created_at": datetime.now().isoformat()}
            await offload((folder / "meta.json").write_text, json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")
            job = await offload(processing_call, state.jobs.enqueue_upload, session_id, destination, filename)
            queued = True
            touch()
            await publish_status()
            return {"job": job}
        except Exception:
            if not queued:
                await offload(shutil.rmtree, folder, ignore_errors=True)
            raise
        finally:
            await file.close()

    @app.post("/api/jobs/session/{session_id}", status_code=202)
    async def hq_session(session_id: str):
        require_processing()
        path = safe_session_path(config.recordings, session_id)
        if not session_id.startswith("meeting_") or not path.is_dir():
            raise HTTPException(404, "Сесію не знайдено.")
        job = await offload(processing_call, state.jobs.enqueue_session_hq, session_id)
        touch()
        await publish_status()
        return {"job": job}

    @app.get("/api/summary/sources")
    async def summary_sources():
        def listing():
            sources = []
            for folder in config.recordings.iterdir():
                if not SESSION_RE.fullmatch(folder.name) or not folder.is_dir() or folder.is_symlink():
                    continue
                meta = _read_recording_meta(folder)
                for name in SUMMARY_FILES:
                    if name.startswith("summary_input.") and not folder.name.startswith("summary_"):
                        continue
                    path = folder / name
                    if not path.is_file() or path.is_symlink():
                        continue
                    stat = path.stat()
                    sources.append({"session_id": folder.name, "file": name,
                                    "label": f"{folder.name} · {FILE_LABELS[name]}", "size": stat.st_size,
                                    "download_name": download_name(folder.name, meta, name),
                                    "summary_download_name": download_name(folder.name, meta, "summary.md"),
                                    "summary_source_download_name": download_name(folder.name, meta, "summary_source.txt"),
                                    "modified": datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(),
                                    "has_summary": (folder / "summary.md").is_file(),
                                    "has_summary_source": (folder / "summary_source.txt").is_file(),
                                    "started_at": meta.get("started_at"), "created_at": meta.get("created_at"),
                                    "ended_at": meta.get("ended_at"), "sources": meta.get("sources"),
                                    "original_filename": meta.get("original_filename")})
            return sorted(sources, key=lambda item: item["modified"], reverse=True)
        return {"sources": await offload(listing)}

    @app.post("/api/jobs/summary", status_code=202)
    async def enqueue_summary(request: Request):
        require_processing()
        try:
            data = await request.json()
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(400, "Некоректні дані підсумку.") from exc
        if not isinstance(data, dict) or not isinstance(data.get("session_id"), str) or not isinstance(data.get("file"), str):
            raise HTTPException(400, "Вкажіть сесію та файл транскрипції.")
        session_id, filename = data["session_id"], data["file"]
        folder = safe_session_path(config.recordings, session_id)
        if filename not in SUMMARY_FILES or (filename.startswith("summary_input.") and not session_id.startswith("summary_")):
            raise HTTPException(400, "Некоректний файл підсумку.")
        if not folder.is_dir():
            raise HTTPException(404, "Сесію не знайдено.")
        source = folder / filename
        if source.is_symlink():
            raise HTTPException(400, "Некоректний файл підсумку.")
        try:
            job = await offload(processing_call, state.summary.enqueue, session_id, filename)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        touch()
        await publish_status()
        return {"job": job}

    @app.post("/api/jobs/summary/upload", status_code=202)
    async def upload_summary(file: UploadFile):
        require_processing()
        filename = Path(file.filename or "").name
        extension = Path(filename).suffix.lower()
        if extension not in {".txt", ".srt", ".md"}:
            raise HTTPException(400, "Непідтримуваний формат текстового файлу.")
        session_id = f"summary_{datetime.now():%Y-%m-%d_%H-%M-%S_%f}"
        folder = config.recordings / session_id
        await offload(folder.mkdir, parents=True, exist_ok=False)
        destination = folder / f"summary_input{extension}"
        total = 0
        decoder = codecs.getincrementaldecoder("utf-8")("strict")
        queued = False
        try:
            out = await offload(destination.open, "wb")
            try:
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_SUMMARY_UPLOAD:
                        raise HTTPException(400, "Текстовий файл перевищує ліміт 20 МіБ.")
                    try:
                        decoder.decode(chunk)
                    except UnicodeDecodeError as exc:
                        raise HTTPException(400, "Текстовий файл має бути у форматі UTF-8.") from exc
                    await offload(out.write, chunk)
                try:
                    decoder.decode(b"", final=True)
                except UnicodeDecodeError as exc:
                    raise HTTPException(400, "Текстовий файл має бути у форматі UTF-8.") from exc
            finally:
                await offload(out.close)
            meta = {"kind": "summary", "original_filename": filename, "created_at": datetime.now().astimezone().isoformat()}
            await offload((folder / "meta.json").write_text, json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")
            job = await offload(processing_call, state.summary.enqueue, session_id, destination.name)
            queued = True
            touch()
            await publish_status()
            return {"job": job}
        except ValueError as exc:
            if not queued:
                await offload(shutil.rmtree, folder, ignore_errors=True)
            raise HTTPException(400, str(exc)) from exc
        except FileNotFoundError as exc:
            if not queued:
                await offload(shutil.rmtree, folder, ignore_errors=True)
            raise HTTPException(404, str(exc)) from exc
        except Exception:
            if not queued:
                await offload(shutil.rmtree, folder, ignore_errors=True)
            raise
        finally:
            await file.close()

    @app.get("/api/llm/status")
    async def llm_status():
        return await offload(state.summary.status)

    @app.get("/api/jobs")
    async def list_jobs():
        return {"jobs": state.jobs.list() + state.summary.list()}

    @app.post("/api/jobs/{job_id}/resume", status_code=202)
    async def resume_job(job_id: str):
        require_processing()
        try:
            job = await offload(processing_call, state.summary.resume if state.summary.owns(job_id) else state.jobs.resume_job, job_id)
        except ValueError as exc:
            raise HTTPException(400 if state.summary.owns(job_id) else 422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        if job is None:
            raise HTTPException(404, "Задачу не знайдено.")
        touch()
        await publish_status()
        return {"job": job}

    @app.post("/api/sessions/{session_id}/resume", status_code=202)
    async def resume_session(session_id: str):
        require_processing()
        path = safe_session_path(config.recordings, session_id)
        if not path.is_dir():
            raise HTTPException(404, "Сесію не знайдено.")
        try:
            job = await offload(processing_call, state.jobs.resume_session, session_id)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        if job is None:
            raise HTTPException(404, "Немає задачі для продовження.")
        touch()
        await publish_status()
        return {"job": job}

    @app.post("/api/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str):
        job = await offload(state.summary.cancel if state.summary.owns(job_id) else state.jobs.cancel, job_id)
        if job is None:
            raise HTTPException(404, "Задачу не знайдено.")
        touch()
        await publish_status()
        return {"job": job}

    @app.post("/api/shutdown")
    async def shutdown(force: int = 0):
        counts = state.jobs.counts()
        if (counts.get("queued") or counts.get("running") or state.summary.busy()) and not force:
            raise HTTPException(409, "Є активні задачі. Підтвердьте примусове вимкнення.")
        touch()
        await send_event({"type": "shutdown", "reason": "user"})
        if force:
            for job in state.jobs.list():
                if job.get("status") in ("queued", "running"):
                    await offload(state.jobs.cancel, job["id"])
            for job in state.summary.list():
                if job.get("status") in ("queued", "running"):
                    await offload(state.summary.cancel, job["id"])
        await offload(state.live.stop)
        state.exiting = True
        if state.uvicorn_server is not None:
            state.loop.call_later(0.2, setattr, state.uvicorn_server, "should_exit", True)
        return {"stopping": True}

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await ws.accept()
        with state.clients_lock:
            state.clients.add(ws)
        try:
            await ws.send_json({"type": "status", **(await offload(status))})
            while True:
                message = await ws.receive_text()
                if message == "ping":
                    await ws.send_json({"type": "pong"})
        except WebSocketDisconnect:
            pass
        finally:
            with state.clients_lock:
                state.clients.discard(ws)

    return app
