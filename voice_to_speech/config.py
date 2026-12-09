"""Local paths and validated persisted settings."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
import os
from pathlib import Path
import threading


DATA_DIR = Path(os.environ.get("VTS_DATA_DIR") or "~/.local/share/voice-to-speech").expanduser()
RECORDINGS = DATA_DIR / "recordings"
MODELS = DATA_DIR / "models"
LLM_MODEL_REPO = "INSAIT-Institute/MamayLM-Gemma-3-12B-IT-v1.0-GGUF"
LLM_MODEL_FILE = "MamayLM-Gemma-3-12B-IT-v1.0.Q4_K_M.gguf"


@dataclass(frozen=True)
class Config:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("VTS_DATA_DIR") or "~/.local/share/voice-to-speech").expanduser())
    port: int = field(default_factory=lambda: int(os.environ.get("VTS_PORT") or "8765"))
    static_dir: Path = Path(__file__).resolve().parent.parent / "static"

    @property
    def recordings(self) -> Path:
        return self.data_dir / "recordings"

    @property
    def models(self) -> Path:
        return self.data_dir / "models"

    @property
    def llm_dir(self) -> Path:
        return self.data_dir / "llm"

    @property
    def llm_server_path(self) -> Path:
        return Path(os.environ.get("VTS_LLAMA_SERVER") or self.llm_dir / "bin" / "llama-server").expanduser()

    @property
    def llm_model_path(self) -> Path:
        return Path(os.environ.get("VTS_LLM_MODEL") or self.models / "llm" / LLM_MODEL_FILE).expanduser()

    @property
    def settings_path(self) -> Path:
        return self.data_dir / "settings.json"


@dataclass
class Settings:
    language: str = "uk"
    glossary: str = ""
    live_model: str = "large-v3-turbo"
    file_model: str = "large-v3"
    system_source: str = "default"
    mic_source: str = "default"
    echo_dedupe: bool = True
    auto_hq: bool = False
    idle_shutdown_minutes: int = 15
    cpu_ceiling_pct: int = field(default_factory=lambda: _env_int("VTS_CPU_CEILING_PCT", 80))
    gpu_ceiling_pct: int = field(default_factory=lambda: _env_int("VTS_GPU_CEILING_PCT", 80))
    cpu_share_gpu_pct: int = field(default_factory=lambda: _env_int("VTS_CPU_SHARE_GPU_PCT", 35))
    cpu_share_hybrid_pct: int = field(default_factory=lambda: _env_int("VTS_CPU_SHARE_HYBRID_PCT", 70))
    cpu_share_cpu_pct: int = field(default_factory=lambda: _env_int("VTS_CPU_SHARE_CPU_PCT", 50))
    emergency_cpu_pct: int = field(default_factory=lambda: _env_int("VTS_EMERGENCY_CPU_PCT", 90))
    emergency_gpu_pct: int = field(default_factory=lambda: _env_int("VTS_EMERGENCY_GPU_PCT", 90))
    emergency_ram_pct: int = field(default_factory=lambda: _env_int("VTS_EMERGENCY_RAM_PCT", 90))
    emergency_samples: int = field(default_factory=lambda: max(1, _env_int("VTS_EMERGENCY_SAMPLES", 2)))
    summary_device: str = "auto"
    hq_device: str = "auto"
    llm_threads: int = 0
    summary_during_live: bool = False


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


class SettingsError(ValueError):
    pass


def validate_settings(values: dict) -> dict:
    if not isinstance(values, dict):
        raise SettingsError("Потрібен об’єкт налаштувань.")
    allowed = {field.name for field in fields(Settings)}
    if set(values) - allowed:
        raise SettingsError("Невідомий параметр налаштувань.")
    result = dict(values)
    if "language" in result and result["language"] not in ("auto", "uk", "en"):
        raise SettingsError("Мова має бути auto, uk або en.")
    if "glossary" in result and (not isinstance(result["glossary"], str) or len(result["glossary"]) > 500):
        raise SettingsError("Словник має містити не більше 500 символів.")
    for key in ("live_model", "file_model"):
        if key in result and result[key] not in ("large-v3", "large-v3-turbo"):
            raise SettingsError("Невідома модель.")
    if "system_source" in result and (not isinstance(result["system_source"], str) or
       not result["system_source"] or len(result["system_source"]) > 250 or
       result["system_source"] == "app:" or
       any(ord(ch) < 32 for ch in result["system_source"])):
        raise SettingsError("Некоректне системне джерело звуку.")
    if "mic_source" in result and (not isinstance(result["mic_source"], str) or
       not result["mic_source"] or result["mic_source"].startswith("app:") or
       len(result["mic_source"]) > 250 or any(ord(ch) < 32 for ch in result["mic_source"])):
        raise SettingsError("Некоректне джерело мікрофона.")
    for key in ("echo_dedupe", "auto_hq"):
        if key in result and type(result[key]) is not bool:
            raise SettingsError("Параметр має бути так або ні.")
    if "idle_shutdown_minutes" in result and (type(result["idle_shutdown_minutes"]) is not int or
       not 0 <= result["idle_shutdown_minutes"] <= 240):
        raise SettingsError("Автовимкнення має бути від 0 до 240 хвилин.")
    ranges = {
        "cpu_ceiling_pct": (30, 95), "gpu_ceiling_pct": (30, 95),
        "cpu_share_gpu_pct": (10, 100), "cpu_share_hybrid_pct": (10, 100),
        "cpu_share_cpu_pct": (10, 100), "emergency_cpu_pct": (50, 100),
        "emergency_gpu_pct": (50, 100), "emergency_ram_pct": (50, 100),
        "emergency_samples": (1, 30),
    }
    names = {"cpu_ceiling_pct": "Стеля CPU", "gpu_ceiling_pct": "Стеля GPU",
             "cpu_share_gpu_pct": "Частка CPU для режиму GPU",
             "cpu_share_hybrid_pct": "Частка CPU для режиму HYBRID",
             "cpu_share_cpu_pct": "Частка CPU для режиму CPU",
             "emergency_cpu_pct": "Аварійний поріг CPU",
             "emergency_gpu_pct": "Аварійний поріг GPU",
             "emergency_ram_pct": "Аварійний поріг RAM",
             "emergency_samples": "Кількість послідовних вимірів"}
    for key, (minimum, maximum) in ranges.items():
        if key in result and (type(result[key]) is not int or not minimum <= result[key] <= maximum):
            raise SettingsError(f"{names[key]}: значення має бути від {minimum} до {maximum}.")
    for key, allowed in {"summary_device": ("auto", "GPU", "HYBRID", "CPU"),
                         "hq_device": ("auto", "GPU", "CPU")}.items():
        if key in result and result[key] not in allowed:
            title = "Пристрій для підсумків" if key == "summary_device" else "Пристрій для якісної транскрипції"
            raise SettingsError(f"{title}: виберіть один із варіантів {', '.join(allowed)}.")
    if "llm_threads" in result and (type(result["llm_threads"]) is not int or
       not 0 <= result["llm_threads"] <= (os.cpu_count() or 1)):
        raise SettingsError(f"Кількість потоків має бути 0 або від 1 до {os.cpu_count() or 1}.")
    if "summary_during_live" in result and type(result["summary_during_live"]) is not bool:
        raise SettingsError("Паралельний підсумок має бути так або ні.")
    return result


class SettingsStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = threading.RLock()
        try:
            stored = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(stored, dict):
                stored.pop("live_transcription", None)
            values = validate_settings(stored)
        except FileNotFoundError:
            values = {}
        except (ValueError, OSError):
            values = {}
        self.value = Settings(**values)

    def snapshot(self) -> Settings:
        with self.lock:
            return Settings(**asdict(self.value))

    def update(self, patch: dict) -> Settings:
        patch = validate_settings(patch)
        with self.lock:
            next_value = Settings(**{**asdict(self.value), **patch})
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(asdict(next_value), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            temporary.replace(self.path)
            self.value = next_value
            return self.snapshot()
