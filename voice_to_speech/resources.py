"""One background slot plus a single dynamic CPU/GPU ceiling.

Priorities: (1) the recording itself, (2) live transcription, (3) exactly one
background job (HQ/upload transcription or a summary) at a time, FIFO.

There are no resource gates: a job that holds the slot always runs.  The normal
control is a dynamic ceiling: while the machine is above CPU_CEILING_PCT (or the
GPU above GPU_CEILING_PCT) our background work is stepped down by ~20 % per
sample, and stepped back up gradually once load falls below the low band.
The single emergency stopper: CPU, GPU util or RAM used at/above 90 % for
EMERGENCY_SAMPLES consecutive samples stops the running background job (never
the live/record session, never anything outside this service); the job ends as
a resumable error.  Everything is written to a rolling resource log so a crash
can be explained afterwards.  The record-only path
(parec -> WAV) never calls into this module.
"""
from __future__ import annotations

from datetime import datetime
import logging
import math
import os
from pathlib import Path
import subprocess
import threading
import time

from . import guard

LOG = logging.getLogger(__name__)


def _env_number(name, default):
    try:
        return type(default)(os.environ.get(name, default))
    except ValueError:
        return default


# ---------------------------------------------------------------- ceilings --
# All user-facing limits live here.  Percentages of CPU are of the whole
# machine (100 % = every logical core busy).
CPU_CEILING_PCT = _env_number("VTS_CPU_CEILING_PCT", 80.0)   # total incl. other apps
CPU_BAND_LOW_PCT = CPU_CEILING_PCT - 10.0                    # hysteresis band 70-80 %
CPU_SHARE_GPU_JOB_PCT = _env_number("VTS_CPU_SHARE_GPU_PCT", 35.0)  # our cap while the GPU does the work
CPU_SHARE_CPU_JOB_PCT = _env_number("VTS_CPU_SHARE_CPU_PCT", 50.0)  # our cap for a CPU fallback job
# An LLM too big for VRAM runs split: GPU first, the remaining layers on the CPU.
CPU_SHARE_HYBRID_JOB_PCT = _env_number("VTS_CPU_SHARE_HYBRID_PCT", 70.0)
CPU_FLOOR_PCT = 5.0              # background never fully stalls
CPU_SESSION_FLOOR_PCT = 15.0     # record-only session: parec + writer always get this
CPU_LIVE_FLOOR_PCT = 30.0        # live session: capture + live Whisper
CPU_DECREASE_FRACTION = 0.20     # step down by 20 % of what we use, per sample above the ceiling
CPU_INCREASE_PCT = 3.0           # additive step up per sample below the low band
CPU_APPLY_MIN_DELTA_PCT = 5.0    # do not rewrite cpu.max for smaller changes
CPU_EMA_ALPHA = 0.5              # smoothing of "other apps" load

GPU_CEILING_PCT = _env_number("VTS_GPU_CEILING_PCT", 80.0)
GPU_BAND_LOW_PCT = GPU_CEILING_PCT - 10.0
GPU_DECREASE_FRACTION = 0.20     # work share drops by 20 % per hot sample
GPU_INCREASE = 0.10              # work share recovers by 10 points per cool sample
GPU_POWER_MIN = 0.25             # at most 3 s pause per 1 s of work (~25 % util)
GPU_PAUSE_MAX_S = 30.0
GPU_JOB_THREADS = 3              # Whisper cpu_threads / llama -t for GPU-backed jobs

SWAP_BUDGET_MB = 16 * 1024       # MemorySwapMax=16G in systemd/limits.conf (display only)
WHISPER_VRAM_MB = {"large-v3": 1600, "large-v3-turbo": 850}
LLM_MIN_GPU_FRACTION = 0.5       # below this the LLM counts as "mostly CPU"

TICK_ACTIVE_S = 2.0
CPU_SAMPLE_GAP_S = 0.25          # on-demand sample when the governor was idle
TICK_IDLE_S = 30.0
GPU_SAMPLE_S = 5.0
ADMISSION_RECHECK_S = 10.0       # BackgroundSlot default when an admit() callback refuses
SERVICE_CGROUP_NAME = "voice-to-speech.service"
CPU_PERIOD_US = 100000

# The only stopper: sustained CPU / GPU util / RAM used at or above these stops our background job.
EMERGENCY_CPU_PCT = _env_number("VTS_EMERGENCY_CPU_PCT", 90.0)
EMERGENCY_GPU_PCT = _env_number("VTS_EMERGENCY_GPU_PCT", 90.0)
EMERGENCY_RAM_PCT = _env_number("VTS_EMERGENCY_RAM_PCT", 90.0)
EMERGENCY_SAMPLES = max(1, _env_number("VTS_EMERGENCY_SAMPLES", 2))
EMERGENCY_NAMES = {"cpu": "процесор", "gpu": "відеокарта", "ram": "пам'ять"}

RESOURCE_LOG_MAX_BYTES = 5 * 1024 * 1024
RESOURCE_LOG_BACKUPS = 1         # resources.log + resources.log.1

GPU_DEVICES = ("GPU", "HYBRID")


class EmergencyStop(RuntimeError):
    """Raised at a safe point after the emergency stopper fired for the running job."""


# ----------------------------------------------------------------- readers --
def read_proc_stat(path="/proc/stat"):
    """Return (busy, total) jiffies over all cores."""
    with open(path, encoding="ascii") as handle:
        values = [int(part) for part in handle.readline().split()[1:]]
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    total = sum(values[:8])
    return total - idle, total


def own_cgroup(path="/proc/self/cgroup"):
    try:
        for line in Path(path).read_text().splitlines():
            if line.startswith("0::"):
                return Path("/sys/fs/cgroup") / line[3:].lstrip("/")
    except OSError:
        pass
    return None


def read_psi(path):
    """Parse a PSI file into {"some": avg10, "full": avg10}; None if missing."""
    try:
        result = {}
        for line in Path(path).read_text().splitlines():
            kind, *fields = line.split()
            values = dict(field.split("=", 1) for field in fields)
            result[kind] = float(values.get("avg10", 0))
        return result
    except (OSError, ValueError):
        return None


def read_meminfo(path="/proc/meminfo"):
    values = {}
    try:
        for line in Path(path).read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                values[key] = int(rest.split()[0]) // 1024
    except (OSError, ValueError, IndexError):
        return None
    return {"total_mb": values.get("MemTotal"), "available_mb": values.get("MemAvailable"),
            "swap_total_mb": values.get("SwapTotal"), "swap_free_mb": values.get("SwapFree")}


def read_gpu():
    """One nvidia-smi call (~50 ms CPU).  Only called while GPU work runs or is about to."""
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                                 "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=3, check=True)
        util, used, total = (int(part.strip()) for part in result.stdout.strip().splitlines()[0].split(",")[:3])
        return {"util_pct": util, "used_mb": used, "total_mb": total, "free_mb": max(0, total - used)}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


class HostReaders:
    """Real /proc and cgroup readers; tests pass a fake with the same methods."""

    def __init__(self, cgroup=None):
        self.cgroup = cgroup if cgroup is not None else own_cgroup()
        self.ncpu = os.cpu_count() or 1
        self._cpu_max = None
        self._warned = False
        if self.cgroup is not None and self.cgroup.name == SERVICE_CGROUP_NAME or os.environ.get("VTS_CPU_CAP") == "1":
            candidate = self.cgroup / "cpu.max" if self.cgroup is not None else None
            if candidate is not None and candidate.is_file() and os.access(candidate, os.W_OK):
                self._cpu_max = candidate
            else:
                LOG.info("cpu.max недоступний для запису — жорсткого ліміту CPU не буде.")
        # Outside the systemd service (tests, terminals) never cap someone else's cgroup.

    def proc_stat(self):
        return read_proc_stat()

    def cgroup_usage_usec(self):
        if self.cgroup is None:
            return None
        try:
            for line in (self.cgroup / "cpu.stat").read_text().splitlines():
                if line.startswith("usage_usec "):
                    return int(line.split()[1])
        except (OSError, ValueError):
            pass
        return None

    def psi(self):
        result = {name: read_psi(f"/proc/pressure/{name}") for name in ("memory", "io", "cpu")}
        result["cgroup_memory"] = read_psi(self.cgroup / "memory.pressure") if self.cgroup else None
        return result

    def meminfo(self):
        return read_meminfo()

    def swap_used_mb(self):
        if self.cgroup is None:
            return None
        try:
            return int((self.cgroup / "memory.swap.current").read_text()) // (1024 * 1024)
        except (OSError, ValueError):
            return None

    def gpu(self):
        return read_gpu()

    def write_cpu_max(self, value):
        """Write cpu.max if it differs; returns False when no cap is possible."""
        if self._cpu_max is None:
            return False
        try:
            if self._cpu_max.read_text().strip() != value:
                self._cpu_max.write_text(value)
            return True
        except OSError as exc:
            if not self._warned:
                LOG.warning("Не вдалося записати cpu.max: %s", exc)
                self._warned = True
            return False


def default_readers():
    return HostReaders()


# ------------------------------------------------------------- controllers --
class CpuController:
    """AIMD with a 70-80 % hysteresis band on *total* machine load.

    Above the ceiling: allowed drops by CPU_DECREASE_FRACTION of what we use.
    Below the low band: allowed grows by CPU_INCREASE_PCT.  Inside the band: hold.
    """

    def __init__(self):
        self.allowed = None
        self.others = None
        self.last_step = None
        self.ceiling = CPU_CEILING_PCT
        self.band_low = CPU_BAND_LOW_PCT

    def start(self, others_pct, floor, share):
        self.others = others_pct if self.others is None else self.others
        self.allowed = self._bound(self.ceiling - self.others, floor, share)

    def _bound(self, value, floor, share):
        headroom = max(floor, self.ceiling - (self.others or 0.0))
        return max(floor, min(value, headroom, max(floor, share)))

    def update(self, system_pct, ours_pct, floor, share):
        others = max(0.0, system_pct - ours_pct)
        self.others = others if self.others is None else CPU_EMA_ALPHA * others + (1 - CPU_EMA_ALPHA) * self.others
        if self.allowed is None:
            self.allowed = self.ceiling - self.others
        before = self.allowed
        self.last_step = None
        if system_pct > self.ceiling:
            # Cut from what we actually use, so the cut takes effect immediately.
            self.allowed = min(self.allowed, ours_pct) * (1.0 - CPU_DECREASE_FRACTION)
            self.last_step = "down"
        elif system_pct < self.band_low:
            self.allowed += CPU_INCREASE_PCT
            self.last_step = "up"
        self.allowed = self._bound(self.allowed, floor, share)
        if abs(self.allowed - before) < 0.05:
            self.last_step = None
        return self.allowed


class GpuPacer:
    """AIMD on our share of GPU time, enforced as a pause between GPU work units.

    power = work / (work + pause); duty = pause / work = 1 / power - 1.
    """

    def __init__(self):
        self.power = 1.0
        self.ceiling = GPU_CEILING_PCT
        self.band_low = GPU_BAND_LOW_PCT

    @property
    def duty(self):
        return 1.0 / self.power - 1.0

    def reset(self):
        self.power = 1.0

    def update(self, util_pct):
        """Return "down", "up" or None for the step taken on this sample."""
        if util_pct is None:
            return None
        before = self.power
        if util_pct > self.ceiling:
            self.power = max(GPU_POWER_MIN, self.power * (1.0 - GPU_DECREASE_FRACTION))
        elif util_pct < self.band_low:
            self.power = min(1.0, self.power + GPU_INCREASE)
        if abs(self.power - before) < 1e-9:
            return None
        return "down" if self.power < before else "up"

    def pause_for(self, work_s):
        return min(GPU_PAUSE_MAX_S, self.duty * max(0.0, work_s))


class ResourceLog:
    """Append-only rolling log of resource samples; never raises."""

    def __init__(self, path, max_bytes=RESOURCE_LOG_MAX_BYTES, backups=RESOURCE_LOG_BACKUPS):
        self.path = Path(path) if path is not None else None
        self.max_bytes = max_bytes
        self.backups = backups
        self._warned = False

    def write(self, line):
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists() and self.path.stat().st_size >= self.max_bytes:
                for index in range(self.backups, 0, -1):
                    source = self.path if index == 1 else self.path.with_name(f"{self.path.name}.{index - 1}")
                    if source.exists():
                        os.replace(source, self.path.with_name(f"{self.path.name}.{index}"))
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except Exception as exc:  # diagnostics must never break the governor
            if not self._warned:
                LOG.warning("Не вдалося записати журнал ресурсів %s: %s", self.path, exc)
                self._warned = True


# -------------------------------------------------------------------- slot --
class BackgroundSlot:
    """A single slot shared by transcription and summary workers.

    Order is FIFO.  Governor.admission never refuses, but an admit() callback that
    does (returns a reason) lets later tickets try: a job that can start now never
    idles behind one that cannot.  Only one job holds the slot at a time.
    """

    def __init__(self, on_change=lambda: None):
        self._condition = threading.Condition()
        self._admitting = threading.Lock()  # admit() + take are atomic across tickets
        self._blocked = set()
        self._next = 0
        self._waiting = {}
        self._holder = None
        self.on_change = on_change

    def ticket(self, label, kind):
        with self._condition:
            self._next += 1
            self._waiting[self._next] = (label, kind)
            self._condition.notify_all()
        self.on_change()
        return self._next

    def forget(self, ticket):
        with self._condition:
            self._blocked.discard(ticket)
            if self._waiting.pop(ticket, None) is not None:
                self._condition.notify_all()

    def holder(self):
        with self._condition:
            return self._holder

    def waiting(self):
        with self._condition:
            return len(self._waiting)

    def next_kind(self):
        with self._condition:
            return self._waiting[min(self._waiting)][1] if self._waiting else None

    def _eligible(self, ticket):
        """Caller holds the condition: every earlier ticket is waiting on its own admission."""
        return self._holder is None and all(other in self._blocked for other in self._waiting if other < ticket)

    def acquire(self, ticket, cancel, admit=None, on_wait=lambda reason: None, poll_s=1.0):
        """Block until this ticket may go (first, or every earlier one is refused),
        the slot is free and admit() passes.

        admit() runs without the slot lock (it may sample hardware and takes the
        governor lock), so lock order is always governor -> slot.
        """
        last = None
        while True:
            with self._condition:
                if cancel.is_set() or ticket not in self._waiting:
                    self._waiting.pop(ticket, None)
                    self._blocked.discard(ticket)
                    self._condition.notify_all()
                    return False
                holder = self._holder
                first = self._eligible(ticket)
            wait_s = poll_s
            if first:
                taken = False
                with self._admitting:
                    with self._condition:
                        go = self._eligible(ticket) and ticket in self._waiting
                    if go:
                        verdict = admit() if admit is not None else None
                        reason, wait_s = verdict if isinstance(verdict, tuple) else (verdict, ADMISSION_RECHECK_S)
                        with self._condition:
                            if reason is None:
                                if self._eligible(ticket) and ticket in self._waiting:
                                    self._holder = self._waiting.pop(ticket)[0]
                                    self._blocked.discard(ticket)
                                    taken = True
                            elif ticket in self._waiting and ticket not in self._blocked:
                                self._blocked.add(ticket)
                            self._condition.notify_all()
                if taken:
                    break
                if not go or reason is None:
                    continue
            elif holder is not None:
                reason = f"Очікує завершення: {holder}"
            else:
                reason = "У черзі"
            if reason != last:
                last = reason
                on_wait(reason)
            with self._condition:
                deadline = time.monotonic() + wait_s
                while not cancel.is_set():
                    remaining = deadline - time.monotonic()
                    # A notify means the queue changed: re-evaluate immediately.
                    if remaining <= 0 or self._condition.wait(min(poll_s, remaining)):
                        break
        self.on_change()
        return True

    def release(self):
        with self._condition:
            self._holder = None
            self._condition.notify_all()
        self.on_change()


# ---------------------------------------------------------------- governor --
def _fmt(value, digits=0):
    if value is None:
        return "-"
    return f"{value:.{digits}f}" if digits else str(round(value))


class Governor:
    def __init__(self, readers=None, *, session_state=lambda: {}, clock=time.monotonic, start_thread=True,
                 log_path=None, settings_store=None):
        self.readers = readers if readers is not None else default_readers()
        self.ncpu = getattr(self.readers, "ncpu", os.cpu_count() or 1)
        self.session_state = session_state
        self.settings_store = settings_store
        self.clock = clock
        self.slot = BackgroundSlot(on_change=self.wake)
        self.cpu = CpuController()
        self.gpu_pacer = GpuPacer()
        self.log = ResourceLog(log_path)
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stopped = threading.Event()
        self._job = None
        self._prev_stat = None
        self._prev_usage = None
        self._system_pct = None
        self._ours_pct = None
        self._stat_at = None
        self._gpu = None
        self._gpu_at = None
        self._mem = None
        self._swap = None
        self._psi = None
        self._applied = None
        self._cpu_limit_signature = None
        self._capped = False
        self._planned = "CPU"
        self._last_line = None
        self._emergency = None           # stop text for the current job once the stopper fired
        self._hot = {"cpu": 0, "gpu": 0, "ram": 0}
        self._hot_values = {}
        self._idle_warned = False
        self._thread = None
        if start_thread:
            self._thread = threading.Thread(target=self._run, name="vts-governor", daemon=True)
            self._thread.start()

    # ---- sampling ----
    def _sample_cpu(self):
        try:
            busy, total = self.readers.proc_stat()
        except (OSError, ValueError, IndexError):
            return
        usage = self.readers.cgroup_usage_usec()
        now = self.clock()
        if self._prev_stat is not None and total > self._prev_stat[1]:
            d_busy, d_total = busy - self._prev_stat[0], total - self._prev_stat[1]
            self._system_pct = 100.0 * d_busy / d_total
            elapsed = now - self._stat_at if self._stat_at is not None else 0
            if usage is not None and self._prev_usage is not None and elapsed > 0:
                self._ours_pct = min(100.0, 100.0 * (usage - self._prev_usage) / (elapsed * 1e6 * self.ncpu))
            else:
                self._ours_pct = 0.0
        self._prev_stat, self._prev_usage, self._stat_at = (busy, total), usage, now

    def _fresh_cpu(self):
        if self._stat_at is None or self.clock() - self._stat_at > 2 * TICK_ACTIVE_S or self._system_pct is None:
            self._sample_cpu()
            time.sleep(CPU_SAMPLE_GAP_S)
            self._sample_cpu()
        return self._system_pct, self._ours_pct

    def _sample_gpu(self, force=False):
        now = self.clock()
        if force or self._gpu_at is None or now - self._gpu_at >= GPU_SAMPLE_S:
            self._gpu = self.readers.gpu()
            self._gpu_at = now
        return self._gpu

    def _others(self):
        if self.cpu.others is not None:
            return self.cpu.others
        system, ours = self._system_pct or 0.0, self._ours_pct or 0.0
        return max(0.0, system - ours)

    def _session(self):
        try:
            state = self.session_state() or {}
        except Exception:
            return None
        if not (state.get("active") or state.get("finishing")):
            return None
        return state.get("mode") or "live"

    def _floor(self, session):
        return CPU_LIVE_FLOOR_PCT if session == "live" else CPU_SESSION_FLOOR_PCT if session else CPU_FLOOR_PCT

    def _setting(self, name, default):
        if self.settings_store is None:
            return default
        try:
            return getattr(self.settings_store.snapshot(), name, default)
        except Exception:
            return default

    def _share(self):
        job = self._job
        return self._share_for(job["device"] if job else "CPU")

    # ---- control loop ----
    def wake(self):
        self._wake.set()

    def _uncap(self):
        if self._capped:
            self.readers.write_cpu_max(f"max {CPU_PERIOD_US}")
            self._capped = False
        self._applied = None

    def tick(self):
        """One control step.  Cheap: a few small /proc reads, nvidia-smi only for GPU jobs."""
        kill = None
        try:
            with self._lock:
                interval, kill = self._tick_locked()
        finally:
            if kill is not None:
                # Outside the lock: stopping llama-server may take a few seconds.
                try:
                    kill()
                except Exception:
                    LOG.exception("Не вдалося аварійно зупинити фонову задачу")
        return interval

    def _tick_locked(self):
        self.cpu.ceiling = float(self._setting("cpu_ceiling_pct", CPU_CEILING_PCT))
        self.cpu.band_low = self.cpu.ceiling - 10.0
        self.gpu_pacer.ceiling = float(self._setting("gpu_ceiling_pct", GPU_CEILING_PCT))
        self.gpu_pacer.band_low = self.gpu_pacer.ceiling - 10.0
        session = self._session()
        job = self._job
        signature = (self.cpu.ceiling, self._share() if job is not None else None)
        if signature != self._cpu_limit_signature:
            self._applied = None
            self._cpu_limit_signature = signature
        if job is None and self.slot.waiting() == 0 and not session:
            self._uncap()
            self._prev_stat = None
            self._system_pct = None      # stale after idle; never counts toward the stopper
            self._hot = dict.fromkeys(self._hot, 0)
            self._idle_warned = False
            return TICK_IDLE_S, None
        self._sample_cpu()
        self._psi = self.readers.psi()
        self._mem = self.readers.meminfo()
        self._swap = self.readers.swap_used_mb()
        floor = self._floor(session)
        if job is None:
            self._uncap()
        elif self._system_pct is not None:
            before = self.cpu.allowed
            self.cpu.update(self._system_pct, self._ours_pct or 0.0, floor, self._share())
            if self.cpu.last_step:
                LOG.info("CPU %s: система %.0f%%, наша служба %.0f%%, дозволено %s%% -> %.0f%%",
                         "крок вниз" if self.cpu.last_step == "down" else "крок вгору",
                         self._system_pct, self._ours_pct or 0.0, _fmt(before), self.cpu.allowed)
            self._apply(floor)
        gpu_fresh = False
        if job is not None and job["device"] in GPU_DEVICES:
            sampled_at = self._gpu_at
            gpu = self._sample_gpu()
            gpu_fresh = self._gpu_at != sampled_at
            before = self.gpu_pacer.power
            step = self.gpu_pacer.update(gpu["util_pct"] if gpu else None)
            if step:
                LOG.info("GPU %s: завантаження %s%%, частка роботи %.0f%% -> %.0f%%, пауза/робота %.2f",
                         "крок вниз" if step == "down" else "крок вгору", gpu["util_pct"],
                         before * 100, self.gpu_pacer.power * 100, self.gpu_pacer.duty)
        self._record(job, session)
        return TICK_ACTIVE_S, self._emergency_check(job, gpu_fresh)

    def _emergency_check(self, job, gpu_fresh):
        """Count consecutive samples at/above the emergency thresholds.

        Returns the running job's kill callable when the stopper fires (called outside the lock)."""
        mem = self._mem or {}
        total, available = mem.get("total_mb"), mem.get("available_mb")
        ram = 100.0 * (total - available) / total if total and available is not None else None
        gpu = self._gpu if job is not None and job["device"] in GPU_DEVICES else None
        settings = self.settings_store.snapshot() if self.settings_store is not None else None
        thresholds = {"cpu": getattr(settings, "emergency_cpu_pct", EMERGENCY_CPU_PCT),
                      "gpu": getattr(settings, "emergency_gpu_pct", EMERGENCY_GPU_PCT),
                      "ram": getattr(settings, "emergency_ram_pct", EMERGENCY_RAM_PCT)}
        samples = getattr(settings, "emergency_samples", EMERGENCY_SAMPLES)
        readings = {"cpu": (self._system_pct, thresholds["cpu"], True),
                    "ram": (ram, thresholds["ram"], True),
                    "gpu": (gpu["util_pct"] if gpu else None, thresholds["gpu"], gpu_fresh)}
        fired = None
        for name, (value, limit, fresh) in readings.items():
            if limit >= 100:
                self._hot[name] = 0
                continue
            if value is None or value < limit:
                self._hot[name] = 0
                continue
            if fresh:
                self._hot[name] += 1
                self._hot_values[name] = value
            if self._hot[name] >= samples and fired is None:
                fired = name
        if fired is None:
            self._idle_warned = False
            return None
        value = self._hot_values[fired]
        limit = readings[fired][1]
        if job is None:
            if not self._idle_warned:
                self._idle_warned = True
                LOG.warning("Аварійний поріг: %s %.0f%% (поріг %.0f%%), фонової задачі немає — нічого не зупиняю. "
                            "Останній стан ресурсів: %s", EMERGENCY_NAMES[fired], value, limit, self._last_line)
            return None
        if self._emergency:
            return None
        self._emergency = (f"Зупинено аварійно: {EMERGENCY_NAMES[fired]} {round(value)} % "
                           f"(поріг {round(limit)} %). Натисніть «Продовжити».")
        LOG.warning("Аварійна зупинка фонової задачі %s: %s %.0f%% >= %.0f%% протягом %d вимірів. "
                    "Останній стан ресурсів: %s", job["label"], EMERGENCY_NAMES[fired], value, limit,
                    samples, self._last_line)
        self.log.write(f"{datetime.now().astimezone().isoformat(timespec='seconds')} EMERGENCY "
                       f"job={job['label']!r} {fired}={value:.0f}% limit={limit:.0f}%")
        return job.get("kill")

    def _record(self, job, session):
        """Append one compact resource line; diagnostics never break the control loop."""
        try:
            mem = self._mem or {}
            gpu = self._gpu if job is not None and job["device"] in GPU_DEVICES else None
            psi = self._psi or {}

            def pair(name):
                values = psi.get(name) or {}
                return f"{_fmt(values.get('some'), 1)}/{_fmt(values.get('full'), 1)}"

            swap_total, swap_free = mem.get("swap_total_mb"), mem.get("swap_free_mb")
            swap_sys = swap_total - swap_free if swap_total is not None and swap_free is not None else None
            line = " ".join([
                datetime.now().astimezone().isoformat(timespec="seconds"),
                f"job={(job['label'] if job else '-')!r}",
                f"dev={job['device'] if job else '-'}",
                f"session={session or '-'}",
                f"waiting={self.slot.waiting()}",
                f"cpu_sys={_fmt(self._system_pct, 1)}%",
                f"cpu_ours={_fmt(self._ours_pct, 1)}%",
                f"cpu_allowed={_fmt(self.cpu.allowed if job else None, 1)}%",
                f"gpu_util={_fmt(gpu['util_pct'] if gpu else None)}%",
                f"gpu_power={round(self.gpu_pacer.power * 100)}%",
                f"vram={_fmt(gpu['used_mb'] if gpu else None)}/{_fmt(gpu['total_mb'] if gpu else None)}MiB",
                f"mem_avail={_fmt(mem.get('available_mb'))}MiB",
                f"swap_sys={_fmt(swap_sys)}MiB",
                f"swap_svc={_fmt(self._swap)}MiB",
                f"psi_mem={pair('memory')}",
                f"psi_io={pair('io')}",
                f"psi_cg_mem={pair('cgroup_memory')}",
            ])
            self._last_line = line
            self.log.write(line)
        except Exception:
            LOG.debug("Не вдалося сформувати рядок журналу ресурсів", exc_info=True)

    def _apply(self, floor):
        allowed = self.cpu.allowed
        if allowed is None:
            return
        if self._applied is not None and abs(allowed - self._applied) < CPU_APPLY_MIN_DELTA_PCT and allowed > floor:
            return
        quota = max(1000, int(allowed / 100.0 * self.ncpu * CPU_PERIOD_US))
        if self.readers.write_cpu_max(f"{quota} {CPU_PERIOD_US}"):
            self._capped = True
        self._applied = allowed

    def _run(self):
        while not self._stopped.is_set():
            try:
                interval = self.tick()
            except Exception:
                LOG.exception("Помилка регулятора ресурсів")
                interval = TICK_IDLE_S
            self._wake.wait(interval)
            self._wake.clear()

    def shutdown(self):
        self._stopped.set()
        self._wake.set()
        if self._capped:
            self.readers.write_cpu_max(f"max {CPU_PERIOD_US}")
            self._capped = False

    # ---- admission ----
    def admission(self, kind, ticket=None, *, model="large-v3", loaded=False, model_path=None):
        """Pick the device and initial CPU allowance; never refuses (always returns None).

        Whisper runs on the GPU when its model fits in free VRAM minus the desktop
        margin, otherwise on the CPU.  An LLM runs on the GPU when it fits whole,
        otherwise split GPU + CPU (llama.cpp -fit), or on the CPU without a GPU.
        """
        with self._lock:
            self.cpu.ceiling = float(self._setting("cpu_ceiling_pct", CPU_CEILING_PCT))
            self.cpu.band_low = self.cpu.ceiling - 10.0
            self._fresh_cpu()
            session = self._session()
            gpu = self._sample_gpu(force=True)
            fits = self._gpu_fit(kind, gpu, model, loaded, model_path)
            forced = self._setting("summary_device" if kind == "llm" else "hq_device", "auto")
            if forced != "auto":
                device = forced
            elif kind == "llm" and gpu is not None:
                device = "GPU" if fits == "full" else "HYBRID"
            else:
                device = "GPU" if fits else "CPU"
            self.cpu.start(self._others(), self._floor(session), self._share_for(device))
            self._planned = device
            LOG.info("Старт фонової задачі (%s) на %s: система %s%%, дозволено CPU %.0f%%, VRAM вільно %s МіБ",
                     kind, device, _fmt(self._system_pct), self.cpu.allowed,
                     _fmt(gpu["free_mb"] if gpu else None))
            return None

    def _share_for(self, device):
        if device == "GPU":
            return self._setting("cpu_share_gpu_pct", CPU_SHARE_GPU_JOB_PCT)
        if device == "HYBRID":
            return self._setting("cpu_share_hybrid_pct", CPU_SHARE_HYBRID_JOB_PCT)
        return self._setting("cpu_share_cpu_pct", CPU_SHARE_CPU_JOB_PCT)

    @staticmethod
    def _gpu_fit(kind, gpu, model, loaded, model_path):
        """Whisper: True when the model fits in free VRAM minus the margin (or is loaded).

        LLM: "full" when the whole model fits, True when at least LLM_MIN_GPU_FRACTION
        does, else False."""
        if gpu is None:
            return False
        margin = guard.required_free_vram_mb(gpu["total_mb"])
        if kind == "whisper":
            return loaded or gpu["free_mb"] - WHISPER_VRAM_MB.get(model, 1600) >= margin
        try:
            size_mb = Path(model_path).stat().st_size // (1024 * 1024) if model_path else 3000
        except OSError:
            size_mb = 3000
        usable = max(0, gpu["free_mb"] - margin)
        fraction = min(1.0, usable / size_mb) if size_mb else 1.0
        return "full" if fraction >= 1.0 else fraction >= LLM_MIN_GPU_FRACTION

    def planned_device(self):
        return self._planned

    def suggested_threads(self, device=None, *, use_override=True):
        configured = self._setting("llm_threads", 0) if use_override else 0
        if configured:
            return configured
        device = device or self.planned_device()
        if device == "GPU":
            return GPU_JOB_THREADS
        if device == "HYBRID":
            # llama.cpp scales with physical cores; hyperthreads only add contention.
            share = self._setting("cpu_share_hybrid_pct", CPU_SHARE_HYBRID_JOB_PCT)
            return max(2, min(self.ncpu // 2, math.floor(share / 100.0 * self.ncpu)))
        share = self._setting("cpu_share_cpu_pct", CPU_SHARE_CPU_JOB_PCT)
        allowed = self.cpu.allowed if self.cpu.allowed is not None else share
        return max(2, math.floor(min(allowed, share) / 100.0 * self.ncpu))

    # ---- job lifecycle (called by workers) ----
    def job_started(self, label, *, device=None, kill=None):
        with self._lock:
            self._job = {"label": label, "device": device or self.planned_device(), "kill": kill,
                         "last_checkpoint": self.clock()}
            self._emergency = None
        self.wake()

    def set_kill(self, kill):
        """Register how to stop the running job's process (e.g. llama-server abort)."""
        with self._lock:
            if self._job is not None:
                self._job["kill"] = kill

    def emergency_stop(self):
        """Stop text once the emergency stopper fired for the current job, else None."""
        return self._emergency

    def set_device(self, device):
        with self._lock:
            if self._job is not None:
                self._job["device"] = device

    def job_finished(self, error=None):
        """Clear the running job; an error is logged with the last resource sample."""
        with self._lock:
            job = self._job
            if error:
                LOG.warning("Фонова задача %s завершилась з помилкою: %s | останній стан ресурсів: %s | журнал: %s",
                            job["label"] if job else "?", error, self._last_line or "немає вимірів",
                            self.log.path or "вимкнено")
                self.log.write(f"{datetime.now().astimezone().isoformat(timespec='seconds')} "
                               f"ERROR job={(job['label'] if job else '?')!r} error={str(error)[:300]!r}")
            self._job = None
            self._emergency = None
            self.gpu_pacer.reset()
        self.wake()

    def checkpoint(self, cancel):
        """Safe point between Whisper segments / LLM requests: GPU pacing, or the emergency stop.

        Never pauses a job; only the sustained 90 % emergency stopper raises here."""
        if self._emergency:
            raise EmergencyStop(self._emergency)
        job = self._job
        if job is None:
            return
        now = self.clock()
        pause = self.gpu_pacer.pause_for(now - job["last_checkpoint"]) if job["device"] in GPU_DEVICES else 0.0
        if pause > 0:
            cancel.wait(pause)
        job["last_checkpoint"] = self.clock()

    # ---- status ----
    def snapshot(self):
        job = self._job
        mem = self._mem or {}
        gpu = self._gpu if job is not None and job["device"] in GPU_DEVICES else None
        return {"cpu_allowed_pct": round(self.cpu.allowed, 1) if job is not None and self.cpu.allowed is not None else None,
                "cpu_system_pct": round(self._system_pct, 1) if self._system_pct is not None else None,
                "cpu_others_pct": round(self.cpu.others, 1) if self.cpu.others is not None else None,
                "cpu_ceiling_pct": self._setting("cpu_ceiling_pct", CPU_CEILING_PCT),
                "cpu_capped": self._capped,
                "gpu_util_pct": gpu["util_pct"] if gpu else None,
                "gpu_ceiling_pct": self._setting("gpu_ceiling_pct", GPU_CEILING_PCT),
                "gpu_power_pct": round(self.gpu_pacer.power * 100),
                "gpu_pause_duty": round(self.gpu_pacer.duty, 2),
                "mem_available_mb": mem.get("available_mb"),
                "swap_used_mb": self._swap,
                "swap_budget_mb": SWAP_BUDGET_MB,
                "psi": self._psi,
                "log_path": str(self.log.path) if self.log.path is not None else None,
                "emergency_pct": {"cpu": self._setting("emergency_cpu_pct", EMERGENCY_CPU_PCT),
                                   "gpu": self._setting("emergency_gpu_pct", EMERGENCY_GPU_PCT),
                                   "ram": self._setting("emergency_ram_pct", EMERGENCY_RAM_PCT)},
                "emergency_stop": self._emergency,
                "background": {"running": job["label"] if job else None,
                               "device": job["device"] if job else None,
                               "waiting": self.slot.waiting()}}
