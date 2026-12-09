"""Background slot, the dynamic CPU/GPU ceiling, admission and the resource log (no real hardware)."""
import json
import logging
import random
import threading
import time

import pytest

from voice_to_speech import resources
from voice_to_speech.config import Config
from voice_to_speech.jobs import JobQueue
from voice_to_speech.resources import BackgroundSlot, CpuController, EmergencyStop, GpuPacer, Governor, ResourceLog
from voice_to_speech.summary import SummaryManager

from test_pipeline import FakeEngine, SettingsBox, wav_file


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class FakeHost:
    """Scripted /proc/stat, cgroup cpu.stat, PSI, meminfo, nvidia-smi and cpu.max."""

    ncpu = 12

    def __init__(self, clock):
        self.clock = clock
        self.busy = self.total = 0
        self.usage = 0
        self.system_pct = 10.0
        self.ours_pct = 0.0
        self.pressure = {}
        self.mem = {"total_mb": 15000, "available_mb": 10000}
        self.gpu_value = None
        self.gpu_calls = 0
        self.writes = []

    def advance(self, seconds=2.0):
        self.clock.now += seconds
        ticks = int(seconds * 100 * self.ncpu)
        self.total += ticks
        self.busy += int(ticks * self.system_pct / 100)
        self.usage += int(seconds * 1e6 * self.ncpu * self.ours_pct / 100)

    def proc_stat(self):
        return self.busy, self.total

    def cgroup_usage_usec(self):
        return self.usage

    def psi(self):
        return self.pressure

    def meminfo(self):
        return self.mem

    def swap_used_mb(self):
        return 0

    def gpu(self):
        self.gpu_calls += 1
        return self.gpu_value

    def write_cpu_max(self, value):
        self.writes.append(value)
        return True


@pytest.fixture
def host():
    clock = FakeClock()
    return FakeHost(clock)


def governor(host, session=None, log_path=None):
    gov = Governor(host, session_state=lambda: session or {}, clock=host.clock, start_thread=False,
                   log_path=log_path)
    gov._fresh_cpu = lambda: (host.system_pct, host.ours_pct)
    return gov


# ------------------------------------------------------------- controller --
def test_cpu_controller_others_ceiling_floor_and_hysteresis():
    cpu = CpuController()
    cpu.start(others_pct=20, floor=5, share=100)
    assert cpu.allowed == 60                     # headroom = 80 % - others
    # Inside the 70-80 % band: hold.
    assert cpu.update(system_pct=75, ours_pct=55, floor=5, share=100) == 60
    assert cpu.last_step is None
    # Above the ceiling: step down by 20 % (of what we actually use, if that is less).
    assert cpu.update(system_pct=90, ours_pct=55, floor=5, share=100) == pytest.approx(44)
    assert cpu.last_step == "down"
    # Still above after the next sample: step down again.
    assert cpu.update(system_pct=90, ours_pct=44, floor=5, share=100) == pytest.approx(35.2)
    # Below the band: add back gradually.
    assert cpu.update(system_pct=50, ours_pct=35, floor=5, share=100) == pytest.approx(38.2)
    assert cpu.last_step == "up"
    # Other apps take almost everything: clamp to the floor, never zero.
    for _ in range(5):
        cpu.update(system_pct=99, ours_pct=4, floor=5, share=100)
    assert cpu.allowed == 5
    # The session floor wins over the controller.
    assert cpu.update(system_pct=99, ours_pct=4, floor=15, share=100) == 15


def test_cpu_controller_share_caps_gpu_jobs():
    cpu = CpuController()
    cpu.start(others_pct=0, floor=5, share=35)
    assert cpu.allowed == 35
    for _ in range(20):
        cpu.update(system_pct=20, ours_pct=20, floor=5, share=35)
    assert cpu.allowed == 35                     # free CPU does not lift a GPU job above its share


def test_cpu_controller_is_stable_under_noisy_load():
    rng = random.Random(7)
    cpu = CpuController()
    cpu.start(others_pct=30, floor=5, share=100)
    applied, history, totals = None, [], []
    for _ in range(300):
        others = 30 + rng.uniform(-5, 5)
        ours = cpu.allowed                       # a CPU-hungry job uses all it may
        system = min(100, others + ours)
        totals.append(system)
        value = cpu.update(system, ours, floor=5, share=100)
        if applied is None or abs(value - applied) >= resources.CPU_APPLY_MIN_DELTA_PCT:
            applied = value
            history.append(value)
    steady = totals[50:]
    assert sum(steady) / len(steady) <= resources.CPU_CEILING_PCT
    assert max(steady) <= resources.CPU_CEILING_PCT + 10
    assert len(history) < 60                     # no cpu.max flapping every tick
    assert all(value >= 5 for value in history)


def test_governor_measures_others_and_writes_cpu_max(host):
    gov = governor(host)
    gov.job_started("job", device="CPU")
    host.system_pct, host.ours_pct = 50, 20
    gov.tick()
    host.advance()
    gov.tick()
    assert round(gov._system_pct) == 50 and round(gov._ours_pct) == 20
    assert round(gov.cpu.others) == 30
    assert host.writes and host.writes[-1].endswith(" 100000")
    quota = int(host.writes[-1].split()[0])
    assert quota <= resources.CPU_SHARE_CPU_JOB_PCT / 100 * 12 * 100000
    gov.job_finished()
    host.advance()
    assert gov.tick() == resources.TICK_IDLE_S
    assert host.writes[-1] == "max 100000"       # no cap while nothing runs


def test_idle_governor_reads_nothing(host):
    gov = governor(host)
    host.proc_stat = lambda: pytest.fail("idle tick must not sample")
    assert gov.tick() == resources.TICK_IDLE_S
    assert host.gpu_calls == 0


# ---------------------------------------------------------------- GPU ------
def test_gpu_pacer_aimd():
    pacer = GpuPacer()
    assert pacer.pause_for(10) == 0
    assert pacer.update(95) == "down"            # > 80 %: our GPU share -20 %
    assert pacer.power == pytest.approx(0.8)
    assert pacer.update(95) == "down"            # still hot on the next sample: -20 % again
    assert pacer.power == pytest.approx(0.64)
    assert pacer.pause_for(4) == pytest.approx(4 * (1 / 0.64 - 1))
    assert pacer.update(75) is None              # inside the band: hold
    assert pacer.update(30) == "up"              # < 70 %: recover gradually
    assert pacer.power == pytest.approx(0.74)
    for _ in range(5):
        pacer.update(30)
    assert pacer.power == 1.0 and pacer.duty == 0
    for _ in range(50):
        pacer.update(100)
    assert pacer.power == resources.GPU_POWER_MIN   # never stalls completely


def test_gpu_admission_and_no_probe_for_cpu_or_record_only(host):
    session = {"active": True, "mode": "record"}
    gov = governor(host, session)
    gov.job_started("cpu job", device="CPU")
    for _ in range(3):
        host.advance()
        gov.tick()
    gov.snapshot()
    assert host.gpu_calls == 0                   # record-only + CPU work: never call nvidia-smi
    gov.job_finished()
    host.gpu_value = {"util_pct": 95, "used_mb": 500, "total_mb": 4096, "free_mb": 3596}
    assert gov.admission("whisper", 1) is None   # a busy GPU only throttles, never refuses
    assert gov.planned_device() == "GPU"
    assert gov.suggested_threads() == resources.GPU_JOB_THREADS


def test_vram_short_runs_whisper_on_cpu_without_waiting(host):
    gov = governor(host)
    host.gpu_value = {"util_pct": 0, "used_mb": 3500, "total_mb": 4096, "free_mb": 596}
    assert gov.admission("whisper", 5) is None
    assert gov.planned_device() == "CPU"
    assert gov.suggested_threads() == 6          # 50 % CPU share on 12 cores


# ---------------------------------------------------- no resource gates ----
def psi(memory_full=0.0, memory_some=0.0, io_full=0.0, cg_full=0.0):
    return {"memory": {"some": memory_some, "full": memory_full}, "io": {"some": 0.0, "full": io_full},
            "cpu": {"some": 50.0}, "cgroup_memory": {"some": 0.0, "full": cg_full}}


def test_admission_never_refuses_for_ram_psi_cpu_or_session(host):
    gov = governor(host, {"active": True, "mode": "live"})
    host.mem = {"total_mb": 15000, "available_mb": 100}
    host.pressure = psi(memory_full=60, memory_some=90, io_full=50, cg_full=40)
    host.system_pct = 99
    host.gpu_value = {"util_pct": 100, "used_mb": 4000, "total_mb": 4096, "free_mb": 96}
    assert gov.admission("whisper", 1) is None
    assert gov.planned_device() == "CPU"
    assert gov.admission("llm", 2) is None
    assert gov.cpu.allowed >= resources.CPU_LIVE_FLOOR_PCT   # the live floor stays


def test_llm_gpu_fit(tmp_path):
    model = tmp_path / "m.gguf"
    with model.open("wb") as handle:
        handle.truncate(4000 * 1024 * 1024)
    roomy = {"util_pct": 0, "used_mb": 0, "total_mb": 4096, "free_mb": 4096}
    assert Governor._gpu_fit("llm", roomy, None, False, model) is True       # >= half fits: split
    tight = {**roomy, "free_mb": 1500}
    assert Governor._gpu_fit("llm", tight, None, False, model) is False
    assert Governor._gpu_fit("llm", None, None, False, model) is False
    small = tmp_path / "s.gguf"
    with small.open("wb") as handle:
        handle.truncate(1000 * 1024 * 1024)
    assert Governor._gpu_fit("llm", roomy, None, False, small) == "full"


def test_pressure_never_pauses_or_stops_a_job_it_only_throttles(host):
    gov = governor(host)
    gov.job_started("summary", device="CPU")
    host.system_pct, host.ours_pct = 60, 40
    gov.tick()
    host.advance()
    host.pressure = psi(memory_full=60, memory_some=90, io_full=50)   # PSI alone never acts
    host.mem = {"total_mb": 15000, "available_mb": 2500}                # 83 % used: below the emergency
    for _ in range(10):
        host.advance()
        gov.tick()
    assert gov.cpu.allowed == resources.CPU_SHARE_CPU_JOB_PCT   # CPU is not busy: no step down
    started = time.monotonic()
    gov.checkpoint(threading.Event())
    assert time.monotonic() - started < .5
    assert gov.snapshot()["psi"]["memory"]["full"] == 60     # PSI is still shown
    assert gov.emergency_stop() is None
    assert not hasattr(gov, "pause_reason") and not hasattr(gov, "hard_stop")


def test_busy_cpu_steps_down_20_percent_per_sample_and_logs(host, caplog):
    gov = governor(host)
    gov.job_started("job", device="CPU")
    host.system_pct, host.ours_pct = 50, 40
    gov.tick()
    host.advance()
    gov.tick()
    assert gov.cpu.allowed == resources.CPU_SHARE_CPU_JOB_PCT
    caplog.set_level(logging.INFO, logger="voice_to_speech.resources")
    host.system_pct = 95
    host.advance()
    gov.tick()
    assert gov.cpu.allowed == pytest.approx(40 * 0.8)
    host.ours_pct = 32
    host.advance()
    gov.tick()
    assert gov.cpu.allowed == pytest.approx(32 * 0.8)  # still hot: -20 % of what we use again
    steps = [record.getMessage() for record in caplog.records if "крок вниз" in record.getMessage()]
    assert len(steps) == 2 and "95%" in steps[0]
    host.system_pct, host.ours_pct = 40, 20
    host.advance()
    gov.tick()
    assert gov.cpu.allowed == pytest.approx(32 * 0.8 + resources.CPU_INCREASE_PCT)
    assert any("крок вгору" in record.getMessage() for record in caplog.records)


def test_gpu_steps_are_logged_and_reset_when_job_ends(host, caplog):
    caplog.set_level(logging.INFO, logger="voice_to_speech.resources")
    gov = governor(host)
    gov.job_started("llm", device="HYBRID")
    host.gpu_value = {"util_pct": 97, "used_mb": 3500, "total_mb": 4096, "free_mb": 596}
    gov.tick()
    assert gov.gpu_pacer.power == pytest.approx(0.8)
    assert any("GPU крок вниз" in record.getMessage() and "97%" in record.getMessage() for record in caplog.records)
    gov.job_finished()
    assert gov.gpu_pacer.power == 1.0


# ------------------------------------------------------- emergency stop ---
def run_hot(gov, host, samples, step_s=2.0):
    for _ in range(samples):
        host.advance(step_s)
        gov.tick()


@pytest.mark.parametrize("resource", ["cpu", "ram", "gpu"])
def test_emergency_stop_fires_only_after_sustained_samples(host, caplog, resource):
    caplog.set_level(logging.WARNING, logger="voice_to_speech.resources")
    gov = governor(host)
    killed = []
    device = "GPU" if resource == "gpu" else "CPU"
    gov.job_started("Підсумок · t.txt", device=device, kill=lambda: killed.append(1))
    host.gpu_value = {"util_pct": 30, "used_mb": 1000, "total_mb": 4096, "free_mb": 3096}
    step = resources.GPU_SAMPLE_S + 1 if resource == "gpu" else 2.0   # every tick takes a fresh sample
    run_hot(gov, host, 2, step)
    if resource == "cpu":
        host.system_pct = 95
    elif resource == "ram":
        host.mem = {"total_mb": 10000, "available_mb": 800}             # 92 % used
    else:
        host.gpu_value = {"util_pct": 96, "used_mb": 3900, "total_mb": 4096, "free_mb": 196}
    run_hot(gov, host, resources.EMERGENCY_SAMPLES - 1, step)
    assert gov.emergency_stop() is None and killed == []                # a spike is ignored
    gov.checkpoint(threading.Event())
    run_hot(gov, host, 1, step)
    text = gov.emergency_stop()
    name = resources.EMERGENCY_NAMES[resource]
    assert killed == [1] and text.startswith(f"Зупинено аварійно: {name} ")
    assert "(поріг 90 %)" in text and "«Продовжити»" in text
    with pytest.raises(EmergencyStop):
        gov.checkpoint(threading.Event())
    run_hot(gov, host, 2, step)
    assert killed == [1]                                                  # fires once per job
    warning = [r.getMessage() for r in caplog.records if "Аварійна зупинка" in r.getMessage()]
    assert len(warning) == 1 and "job='Підсумок · t.txt'" in warning[0]   # with the last resource line
    gov.job_finished(text)
    assert gov.emergency_stop() is None


def test_emergency_counter_resets_after_a_cool_sample(host):
    gov = governor(host)
    killed = []
    gov.job_started("job", device="CPU", kill=lambda: killed.append(1))
    run_hot(gov, host, 1)
    for value in (95, 50, 95, 50, 95):
        host.system_pct = value
        run_hot(gov, host, 1)
    assert killed == [] and gov.emergency_stop() is None


def test_emergency_without_background_job_only_warns(host, caplog):
    caplog.set_level(logging.WARNING, logger="voice_to_speech.resources")
    gov = governor(host, {"active": True, "mode": "live"})
    host.system_pct = 97
    host.mem = {"total_mb": 10000, "available_mb": 500}
    run_hot(gov, host, 5)
    assert gov.emergency_stop() is None
    warnings = [r.getMessage() for r in caplog.records if "фонової задачі немає" in r.getMessage()]
    assert len(warnings) == 1                                             # once per episode
    assert gov.admission("whisper", 1) is None                            # never refuses admission
    gov.job_started("bg", device="CPU")
    gov.checkpoint(threading.Event())                                     # never pauses


def test_emergency_stop_ends_transcription_as_resumable_error(tmp_path, host):
    gov = governor(host)
    text = "Зупинено аварійно: пам'ять 92 % (поріг 90 %). Натисніть «Продовжити»."
    original = gov.job_started

    def started(label, **kwargs):
        original(label, **kwargs)
        gov._emergency = text                     # as if the stopper fired during this job

    gov.job_started = started
    engine = FakeEngine()
    queue = JobQueue(tmp_path, SettingsBox(), engine, governor=gov)
    path = tmp_path / "upload_1" / "original.wav"
    wav_file(path)
    queue.enqueue_upload("upload_1", path, "one.wav")
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and queue.list()[0]["status"] != "error":
        time.sleep(.02)
    queue.shutdown(2)
    job = queue.list()[0]
    assert job["status"] == "error" and job["error"] == text
    assert job["stage"] == "Зупинено аварійно"
    assert gov.slot.holder() is None and gov.emergency_stop() is None
    assert queue._file_handle is None                                     # model dropped to free memory


def test_llama_abort_stops_the_server_and_blocks_restart(tmp_path):
    from voice_to_speech.summary import LlamaServer, LlmError

    server = LlamaServer(tmp_path / "llama-server", tmp_path / "m.gguf", tmp_path / "log")
    stopped = []
    server.stop = lambda: stopped.append(1)
    server.abort()
    assert stopped == [1]
    with pytest.raises(LlmError, match="аварійно"):
        server._start()


# ---------------------------------------------------------- resource log ---
def test_resource_log_lines_session_only_and_error_warning(tmp_path, host, caplog):
    log_path = tmp_path / "logs" / "resources.log"
    session = {"active": False, "mode": "record"}
    gov = governor(host, session, log_path=log_path)
    assert gov.tick() == resources.TICK_IDLE_S
    assert not log_path.exists()                     # idle: nothing sampled or written
    session["active"] = True
    assert gov.tick() == resources.TICK_ACTIVE_S     # a session alone is logged, but never capped
    assert host.writes == [] and host.gpu_calls == 0
    host.pressure = psi(memory_full=1.5, memory_some=4)
    host.mem = {"total_mb": 15000, "available_mb": 2048, "swap_total_mb": 32768, "swap_free_mb": 20000}
    gov.job_started("Транскрипція · a.wav", device="GPU")
    host.gpu_value = {"util_pct": 42, "used_mb": 3000, "total_mb": 4096, "free_mb": 1096}
    host.advance()
    gov.tick()
    line = log_path.read_text(encoding="utf-8").splitlines()[-1]
    for part in ("job='Транскрипція · a.wav'", "dev=GPU", "session=record", "gpu_util=42%", "vram=3000/4096MiB",
                 "mem_avail=2048MiB", "swap_sys=12768MiB", "psi_mem=4.0/1.5", "cpu_allowed="):
        assert part in line
    assert gov.snapshot()["log_path"] == str(log_path)
    caplog.set_level(logging.WARNING, logger="voice_to_speech.resources")
    gov.job_finished("CUDA out of memory")
    warning = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING][-1]
    assert "CUDA out of memory" in warning and line in warning
    assert "ERROR job='Транскрипція · a.wav'" in log_path.read_text(encoding="utf-8")


def test_resource_log_rotates_and_never_raises(tmp_path):
    path = tmp_path / "logs" / "resources.log"
    log = ResourceLog(path, max_bytes=100)
    for index in range(30):
        log.write(f"line {index:03d} " + "x" * 20)
    assert path.exists() and path.with_name("resources.log.1").exists()
    assert not path.with_name("resources.log.2").exists()
    assert path.stat().st_size < 200
    blocked = tmp_path / "file"
    blocked.write_text("")
    ResourceLog(blocked / "sub" / "resources.log").write("never raises")   # parent is a file


# ------------------------------------------------------------------ slot ---
def test_slot_is_fifo_and_single():
    slot = BackgroundSlot()
    order, running = [], []
    tickets = [slot.ticket(f"job{index}", "whisper" if index % 2 else "llm") for index in range(4)]
    assert slot.next_kind() == "llm"

    def run(ticket, name):
        assert slot.acquire(ticket, threading.Event(), poll_s=.01)
        running.append(name)
        assert len(running) == 1
        order.append(name)
        time.sleep(.02)
        running.remove(name)
        slot.release()

    threads = [threading.Thread(target=run, args=(ticket, f"job{index}"))
               for index, ticket in reversed(list(enumerate(tickets)))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    assert order == ["job0", "job1", "job2", "job3"]


def test_slot_cancel_and_forget_do_not_block_followers():
    slot = BackgroundSlot()
    first, second = slot.ticket("a", "llm"), slot.ticket("b", "llm")
    cancel = threading.Event()
    cancel.set()
    assert not slot.acquire(first, cancel, poll_s=.01)
    assert slot.acquire(second, threading.Event(), poll_s=.01)
    slot.release()
    third = slot.ticket("c", "llm")
    slot.forget(third)
    assert not slot.acquire(third, threading.Event(), poll_s=.01)


def test_slot_reports_waiting_reasons_and_admission():
    slot = BackgroundSlot()
    ticket = slot.ticket("a", "whisper")
    verdicts = iter([("Тестова відмова", .01), None])
    reasons = []
    assert slot.acquire(ticket, threading.Event(), lambda: next(verdicts), reasons.append, poll_s=.01)
    assert reasons == ["Тестова відмова"]
    other = slot.ticket("b", "llm")
    seen = []
    thread = threading.Thread(target=lambda: slot.acquire(other, threading.Event(), on_wait=seen.append, poll_s=.01))
    thread.start()
    time.sleep(.05)
    assert seen == ["Очікує завершення: a"]
    slot.release()
    thread.join(2)
    slot.release()


# ----------------------------------------------------- queue integration ---
class SummaryServer:
    def __init__(self, *_):
        self.model_used = "fake · CPU"
        self.threads = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def stop(self):
        pass

    def chat(self, messages, max_tokens, temperature=.3, schema=None):
        if "overview" in schema["properties"]:
            return json.dumps({"overview": ["Огляд."]})
        return json.dumps({"title": "Тема", "summary": "Опис.", "points": [], "facts": [], "decisions": [],
                           "tasks": [], "open_questions": []})


def test_transcription_and_summary_share_one_fifo_slot(tmp_path, host):
    gov = governor(host)
    starts, active, overlap = [], [], []
    original_start, original_finish = gov.job_started, gov.job_finished

    def job_started(label, **kwargs):
        overlap.append(bool(active))
        active.append(label)
        starts.append(label)
        original_start(label, **kwargs)

    def job_finished(error=None):
        active.clear()
        original_finish(error)

    gov.job_started, gov.job_finished = job_started, job_finished
    config = Config(data_dir=tmp_path)
    for path in (config.llm_server_path, config.llm_model_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    engine = FakeEngine()
    engine.gate = threading.Event()
    jobs = JobQueue(config.recordings, SettingsBox(), engine, governor=gov)
    summary = SummaryManager(config.recordings, config, lambda _: None, lambda: None, lambda: None,
                             SummaryServer, governor=gov)
    first = config.recordings / "upload_1" / "original.wav"
    wav_file(first)
    second = config.recordings / "upload_2" / "original.wav"
    wav_file(second)
    folder = config.recordings / "meeting_2026-01-01_00-00-00"
    folder.mkdir(parents=True)
    (folder / "transcript.txt").write_text("[00:00:01] [Система] Тема\n", encoding="utf-8")
    jobs.enqueue_upload("upload_1", first, "one.wav")
    engine.entered.wait(2)
    summary_job = summary.enqueue(folder.name, "transcript.txt")
    jobs.enqueue_upload("upload_2", second, "two.wav")
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and summary.get(summary_job["id"])["stage"] != "Очікує завершення: Транскрипція · one.wav":
        time.sleep(.02)
    assert summary.get(summary_job["id"])["stage"] == "Очікує завершення: Транскрипція · one.wav"
    engine.gate.set()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not (
            all(job["status"] == "done" for job in jobs.list()) and summary.get(summary_job["id"])["status"] == "done"):
        time.sleep(.02)
    jobs.shutdown(2)
    summary.shutdown(2)
    assert starts == ["Транскрипція · one.wav", summary_job["name"], "Транскрипція · two.wav"]
    assert not any(overlap)


def test_session_throttles_background_but_never_pauses_it(host):
    session = {"active": False, "mode": "live"}
    gov = governor(host, session)
    gov.job_started("bg", device="CPU")
    host.system_pct, host.ours_pct = 70, 40
    gov.tick()
    host.advance()
    gov.tick()
    session["active"] = True                    # live session starts; other apps leave too little headroom
    host.system_pct, host.ours_pct = 88, 40     # above the 80 % ceiling, below the 90 % emergency
    for _ in range(3):
        host.advance()
        gov.tick()
    assert gov.cpu.allowed == resources.CPU_LIVE_FLOOR_PCT   # throttled to the session floor
    started = time.monotonic()
    gov.checkpoint(threading.Event())
    assert time.monotonic() - started < .5      # no pause at the safe point
    assert not hasattr(gov, "live_admission")   # live transcription is never refused


def test_server_always_starts_live_and_reports_resources(tmp_path):
    from test_server_record import SOURCES, connected
    from test_server import make_app, run_test

    app = make_app(tmp_path)

    async def exercise():
        async with connected(app) as client:
            started = await client.post("/api/session/start", json={**SOURCES, "mode": "live"})
            assert started.status_code == 200
            assert started.json()["notice"] is None
            status = (await client.get("/api/status")).json()
            assert status["session"]["mode"] == "live"
            resources_state = status["resources"]
            assert resources_state["cpu_ceiling_pct"] == resources.CPU_CEILING_PCT
            assert resources_state["log_path"].endswith("logs/resources.log")
            assert resources_state["background"] == {"running": None, "device": None, "waiting": 0}
            assert "pressure" not in resources_state
            await client.post("/api/session/stop")

    run_test(exercise())


def test_failed_transcription_reports_error_to_governor_without_retry(tmp_path, host):
    gov = governor(host)
    finished = []
    original = gov.job_finished
    gov.job_finished = lambda error=None: (finished.append(error), original(error))
    engine = FakeEngine()
    engine.fail = True
    queue = JobQueue(tmp_path, SettingsBox(), engine, governor=gov)
    path = tmp_path / "upload_1" / "original.wav"
    wav_file(path)
    queue.enqueue_upload("upload_1", path, "one.wav")
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and queue.list()[0]["status"] != "error":
        time.sleep(.02)
    queue.shutdown(2)
    assert queue.list()[0]["status"] == "error"
    assert finished == ["тестова помилка"]
    assert gov.slot.holder() is None


def test_slot_lets_a_ready_job_pass_one_waiting_for_resources():
    slot = BackgroundSlot()
    summary, transcription = slot.ticket("summary", "llm"), slot.ticket("hq", "whisper")
    stop = threading.Event()
    reasons = []
    blocked = threading.Thread(target=lambda: slot.acquire(
        summary, stop, lambda: ("Тестова відмова", .01), reasons.append, poll_s=.01))
    blocked.start()
    time.sleep(.05)
    # The summary is refused, so the later transcription may take the slot.
    assert slot.acquire(transcription, threading.Event(), lambda: None, poll_s=.01)
    assert slot.holder() == "hq"
    slot.release()
    stop.set()
    blocked.join(2)
    assert reasons == ["Тестова відмова"]


def test_slot_keeps_fifo_while_the_first_job_has_not_been_refused():
    slot = BackgroundSlot()
    first, second = slot.ticket("a", "llm"), slot.ticket("b", "whisper")
    seen = []
    thread = threading.Thread(target=lambda: seen.append(slot.acquire(second, threading.Event(), lambda: None, poll_s=.01)))
    thread.start()
    time.sleep(.05)
    assert seen == []                         # "a" never tried and failed: "b" waits its turn
    assert slot.acquire(first, threading.Event(), lambda: None, poll_s=.01)
    slot.release()
    thread.join(2)
    assert seen == [True]
    slot.release()


def test_llm_never_waits_for_vram_and_runs_split_on_gpu_and_cpu(host, tmp_path):
    model = tmp_path / "m.gguf"
    with model.open("wb") as handle:
        handle.truncate(7000 * 1024 * 1024)
    gov = governor(host)
    host.gpu_value = {"util_pct": 20, "used_mb": 1100, "total_mb": 4096, "free_mb": 2900}
    host.mem = {"total_mb": 15000, "available_mb": 300}       # low RAM never blocks a summary
    assert gov.admission("llm", 1, model_path=model) is None
    assert gov.planned_device() == "HYBRID"
    assert gov.suggested_threads() == 6       # physical cores of 12 logical
    assert gov._share_for("HYBRID") == resources.CPU_SHARE_HYBRID_JOB_PCT
